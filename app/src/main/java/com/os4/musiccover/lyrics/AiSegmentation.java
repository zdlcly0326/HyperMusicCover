package com.os4.musiccover.lyrics;

import com.os4.musiccover.Gen;
import com.os4.musiccover.Http;
import com.os4.musiccover.Main;
import com.os4.musiccover.Settings;
import com.os4.musiccover.Xp;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * AI 分词 + 上色 (fork addition): one call to a user-configured OpenAI-compatible endpoint
 * segments a whole song's lines, marks each line's emotionally heaviest words, gives each
 * line an emotion colour and the song a two-colour palette. The result is cached per song
 * (memory and a file), so switching the colouring mode in settings never re-asks the model.
 *
 * The segmentation prompt and the reasoning-suppression ladder are adapted from Folia
 * (github.com/chthollyphile/folia-major, AGPL-3.0, shared/lyricSegmentationPrompt.mjs);
 * the keyword/colour/palette parts are new. This module is AGPL-3.0 as well.
 *
 * Everything here fails silently: a bad endpoint, a timeout or an answer that does not
 * validate leaves the lyrics exactly as they were. The API key is only ever put in the
 * Authorization header - never in a log line.
 */
final class AiSegmentation {

    private AiSegmentation() {
    }

    private static final String TAG = "[MCLyricAI] ";

    /** One song's whole answer, validated against the lines it was asked about. */
    static final class Result {
        /** Per line: segment character ends, or null when that line's split was unusable. */
        final int[][] segEnds;
        /** Per line, per segment: the emotionally heaviest words. Null with segEnds. */
        final boolean[][] keyword;
        /** Per line, per segment: that keyword's own colour as ARGB, 0 = use accent. */
        final int[][] keywordColor;
        /** Per line: the emotion colour as ARGB, 0 when none was usable. */
        final int[] lineColor;
        /** The song's palette as ARGB, 0 when none was usable. */
        final int primary;
        final int accent;

        Result(int[][] segEnds, boolean[][] keyword, int[][] keywordColor,
               int[] lineColor, int primary, int accent) {
            this.segEnds = segEnds;
            this.keyword = keyword;
            this.keywordColor = keywordColor;
            this.lineColor = lineColor;
            this.primary = primary;
            this.accent = accent;
        }
    }

    /** Asked about, or answered: one call per song per process, whatever the outcome. */
    private static final Set<String> IN_FLIGHT =
            Collections.newSetFromMap(new ConcurrentHashMap<String, Boolean>());
    private static final Map<String, Result> MEMORY = new ConcurrentHashMap<>();
    /** Songs whose last attempt failed/incomplete: retryable after this time (ms). */
    private static final Map<String, Long> RETRY_AFTER = new ConcurrentHashMap<>();
    private static final long RETRY_COOLDOWN_MS = 60000;

    // Sanity ceilings only - chunking below means ordinary songs of any length are asked.
    private static final int MAX_LINES = 2000;
    private static final int MAX_CHARS = 200000;
    /** Lines per model request: small enough that the answer never truncates. */
    private static final int CHUNK_LINES = 50;

    /** Whether the feature is on and configured enough to ask anything. */
    static boolean configured() {
        return Settings.AI_SEG.on()
                && !trim(Settings.AI_SEG_URL.get()).isEmpty()
                && !trim(Settings.AI_SEG_MODEL.get()).isEmpty();
    }

    private static String trim(String s) {
        return s == null ? "" : s.trim();
    }

    /**
     * The cache identity of a song's lyric: the track key plus every line's text. The same
     * song read from a different source is different lines and gets its own answer, which
     * is correct - the segments have to match the lines on screen character for character.
     */
    static String hashOf(String key, List<LyricLine> lines) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            md.update(key.getBytes(StandardCharsets.UTF_8));
            for (LyricLine l : lines) {
                md.update((byte) '\n');
                md.update(l.text.getBytes(StandardCharsets.UTF_8));
            }
            StringBuilder sb = new StringBuilder();
            for (byte b : md.digest()) sb.append(String.format("%02x", b));
            return sb.toString();
        } catch (Throwable t) {
            return null;
        }
    }

    /** The answer already in memory for this hash, or null. Main thread, no I/O. */
    static Result cached(String hash) {
        return hash == null ? null : MEMORY.get(hash);
    }

    /**
     * Asks for a song's answer if there is none: the disk cache first, then the model, on a
     * background thread. [onReady] runs on the main thread with the hash and the result
     * (null when nothing usable came back); the caller checks the song is still current.
     */
    static void maybe(final String hash, final List<LyricLine> lines,
                      final java.util.function.Consumer<Result> onReady) {
        if (hash == null || !configured()) return;
        Long retryAfter = RETRY_AFTER.get(hash);
        if (retryAfter != null && System.currentTimeMillis() < retryAfter) return;
        if (lines.isEmpty() || lines.size() > MAX_LINES) return;
        int chars = 0;
        for (LyricLine l : lines) chars += l.text.length();
        if (chars == 0 || chars > MAX_CHARS) return;
        if (!IN_FLIGHT.add(hash)) return;
        final List<LyricLine> asked = new ArrayList<>(lines);
        Gen.thread("MCLyricAI", () -> {
            Result result = null;
            boolean complete = false;
            try {
                result = readDisk(hash, asked);
                if (result != null) {
                    complete = isComplete(result, asked);
                } else {
                    result = askChunked(asked);
                    if (result != null) {
                        complete = isComplete(result, asked);
                        // Only a complete answer is cached on disk; a partial one is
                        // shown now and re-asked after the cooldown, never frozen in.
                        if (complete) writeDisk(hash, serialize(result, asked));
                    }
                }
            } catch (Throwable t) {
                Xp.w(TAG + "failed: " + t.getClass().getSimpleName());
            } finally {
                IN_FLIGHT.remove(hash);
            }
            if (result != null && complete) {
                MEMORY.put(hash, result);
                RETRY_AFTER.remove(hash);
            } else {
                // No permanent blacklist: a failed or partial song may be retried
                // once the cooldown passes (next time its lines are put up).
                RETRY_AFTER.put(hash, System.currentTimeMillis() + RETRY_COOLDOWN_MS);
            }
            final Result done = result;
            Main.main().post(() -> onReady.accept(done));
        });
    }

    /** Drops every cached answer, memory and disk, so the next song asks again. */
    static void clearCache() {
        MEMORY.clear();
        RETRY_AFTER.clear();
        Gen.thread("MCLyricAIClear", () -> {
            try {
                File dir = cacheDir();
                File[] files = dir == null ? null : dir.listFiles();
                if (files != null) for (File f : files) f.delete();
            } catch (Throwable ignored) {
            }
        });
    }

    // ------------------------------------------------------------------ the model

    /**
     * Adapted from Folia's SEGMENTATION_SYSTEM_PROMPT (AGPL-3.0): its lossless rules and
     * examples, extended to also return each line's keywords and emotion colour and the
     * song's palette in the same single answer.
     */
    private static final String SYSTEM_PROMPT = String.join("\n",
            "You segment song lyrics into words for a typography engine, and colour them.",
            "",
            "You receive numbered lyric lines. For each line, split it into the units a human",
            "reader would treat as single words, mark its emotionally heaviest words, and give",
            "it a colour. Also choose a two-colour palette for the whole song.",
            "",
            "Hard rules, in priority order:",
            "1. Lossless. Concatenating one line's segments must reproduce that line character",
            "   for character, including every space, punctuation mark and symbol. Never add,",
            "   drop, reorder or normalise a character. Never translate, romanise, or correct",
            "   spelling.",
            "2. Same count. Return exactly one entry per input line, in the same order.",
            "3. Split at meaning, not at characters. For Chinese, Japanese and Korean, group",
            "   characters into real words and set phrases (\u4e0d\u77e5\u9053 / \u5b64\u72ec\u7684 /",
            "   \u30ad\u30e9\u30ad\u30e9), not one character per segment. Keep verb-complement and",
            "   noun-suffix pairs together when they read as one word.",
            "4. One word per segment. A segment carries a single content word plus the",
            "   grammatical tail glued to it. If a segment still holds a second noun, verb or",
            "   adjective, split it again. Spaces are not the only split points: a Japanese or",
            "   Chinese line usually has none and still needs one segment per word. Returning",
            "   a whole clause, or a whole line, as one segment is a failure.",
            "5. Japanese specifically: split before every content word, and keep each content",
            "   word together with the okurigana, auxiliaries and particles that follow it.",
            "   Sentence-final particles attach to what precedes them.",
            "6. Keep space-delimited words whole for Latin scripts, contractions included.",
            "7. Attach trailing punctuation to the segment it follows. A bracket or quote",
            "   stays in one segment with the text it wraps. A space belongs to the segment",
            "   that precedes it.",
            "8. The \"N. \" prefix is numbering added by this request. It is NOT part of the",
            "   lyric. Never include it in a segment.",
            "",
            "For each line also return:",
            "- \"keywords\": the 1-2 segments carrying the line's emotional weight - the word",
            "  the singer leans on. A keyword MUST be a content word: a noun, verb, adjective",
            "  or vivid image. NEVER mark a function word or pronoun - never \u7684 \u4e86 \u662f",
            "  \u6211 \u4f60 \u4ed6 \u5979 \u5b83 \u8fd9 \u90a3 \u548c \u5728 \u6709 \u4e0d \u6ca1 \u5c31 \u90fd \u4e5f \u8fd8 \u53c8 \u628a \u88ab \u7ed9",
            "  \u7740 \u8fc7 \u5417 \u5462 \u5427 \u554a, and never the/a/an/is/are/I/you. Each keyword carries",
            "  its OWN colour, chosen for that word's image and feeling: keywords in the same",
            "  song should differ from each other in hue, not repeat one accent colour, while",
            "  staying harmonious with the palette and bright enough on a dark screen.",
            "  Shape: [{\"i\": segmentIndex, \"color\": \"#RRGGBB\"}]. Empty if none stands out.",
            "- \"color\": the line's emotion as a hex colour \"#RRGGBB\". The lyrics sit on a",
            "  dark lock screen, so keep it bright enough to read (light, saturated colours).",
            "",
            "And \"palette\" for the whole song: \"primary\" (the main lyric colour) and",
            "\"accent\" (a contrasting highlight), both \"#RRGGBB\", bright enough to read on",
            "a dark background and harmonious with the song's mood.",
            "",
            "Examples. Given:",
            "  1. \u628a\u56de\u5fc6\u62fc\u597d\u7ed9\u4f60",
            "  2. It's unbelievable, isn't it?",
            "  3. \u3044\u3063\u3071\u3044\u3042\u308b\u3093\u3060\u3088\u6b32\u3057\u3044\u3082\u306e",
            "answer in this shape (colours are illustrative):",
            "  {\"palette\":{\"primary\":\"#F5D7A1\",\"accent\":\"#FF7A59\"},\"lines\":[",
            "   {\"segments\":[\"\u628a\",\"\u56de\u5fc6\",\"\u62fc\u597d\",\"\u7ed9\",\"\u4f60\"],",
            "    \"keywords\":[{\"i\":1,\"color\":\"#FFB35C\"}],\"color\":\"#F2C894\"},",
            "   {\"segments\":[\"It's \",\"unbelievable, \",\"isn't \",\"it?\"],",
            "    \"keywords\":[{\"i\":1,\"color\":\"#7AC7FF\"}],\"color\":\"#A8D8FF\"},",
            "   {\"segments\":[\"\u3044\u3063\u3071\u3044\",\"\u3042\u308b\u3093\u3060\u3088\",\"\u6b32\u3057\u3044\",\"\u3082\u306e\"],",
            "    \"keywords\":[{\"i\":2,\"color\":\"#FF8FA3\"}],\"color\":\"#FFD3A8\"}]}",
            "",
            "Respond with JSON only, exactly that shape. No prose, no code fence.");

    private static String userPrompt(List<LyricLine> lines) {
        StringBuilder sb = new StringBuilder();
        sb.append("Segment and colour these ").append(lines.size()).append(" lyric lines.\n\n");
        for (int i = 0; i < lines.size(); i++) {
            sb.append(i + 1).append(". ").append(lines.get(i).text).append('\n');
        }
        return sb.toString();
    }


    /** Every non-empty line got a usable split. */
    private static boolean isComplete(Result r, List<LyricLine> lines) {
        for (int i = 0; i < lines.size(); i++) {
            if (!lines.get(i).text.trim().isEmpty()
                    && (i >= r.segEnds.length || r.segEnds[i] == null)) return false;
        }
        return true;
    }

    /**
     * Asks in chunks of CHUNK_LINES so long songs never truncate, retries each chunk,
     * then re-asks just the lines still missing a split. Null when nothing usable.
     * No local fallback segmentation: lines the model never answers stay undecorated.
     */
    private static Result askChunked(List<LyricLine> lines) throws Exception {
        int n = lines.size();
        int[][] segEnds = new int[n][];
        boolean[][] keyword = new boolean[n][];
        int[][] keywordColor = new int[n][];
        int[] lineColor = new int[n];
        int[] palette = new int[2];
        List<Integer> all = new ArrayList<>();
        for (int i = 0; i < n; i++) all.add(i);
        askInto(lines, all, segEnds, keyword, keywordColor, lineColor, palette, 3);
        // Missing-line rounds: only the lines still without a split are re-asked.
        for (int round = 0; round < 2; round++) {
            List<Integer> missing = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                if (segEnds[i] == null && !lines.get(i).text.trim().isEmpty()) missing.add(i);
            }
            if (missing.isEmpty()) break;
            askInto(lines, missing, segEnds, keyword, keywordColor, lineColor, palette, 2);
        }
        boolean any = palette[0] != 0 || palette[1] != 0;
        for (int i = 0; i < n && !any; i++) any = segEnds[i] != null || lineColor[i] != 0;
        return any ? new Result(segEnds, keyword, keywordColor, lineColor,
                palette[0], palette[1]) : null;
    }

    /** Asks for the given line indexes, CHUNK_LINES at a time, merging what validates. */
    private static void askInto(List<LyricLine> lines, List<Integer> indexes,
                                int[][] segEnds, boolean[][] keyword, int[][] keywordColor,
                                int[] lineColor, int[] palette, int attempts) throws Exception {
        for (int from = 0; from < indexes.size(); from += CHUNK_LINES) {
            List<Integer> chunkIdx = indexes.subList(from,
                    Math.min(indexes.size(), from + CHUNK_LINES));
            List<LyricLine> chunk = new ArrayList<>();
            for (int idx : chunkIdx) chunk.add(lines.get(idx));
            for (int attempt = 0; attempt < attempts; attempt++) {
                if (attempt > 0) Thread.sleep(1000L * attempt);
                boolean chunkDone = true;
                for (int idx : chunkIdx) {
                    if (segEnds[idx] == null && !lines.get(idx).text.trim().isEmpty()) {
                        chunkDone = false;
                        break;
                    }
                }
                if (chunkDone) break;
                String json = askModel(chunk);
                if (json == null) continue;
                Result part = parse(json, chunk);
                if (part == null) continue;
                if (palette[0] == 0) palette[0] = part.primary;
                if (palette[1] == 0) palette[1] = part.accent;
                for (int k = 0; k < chunkIdx.size(); k++) {
                    int idx = chunkIdx.get(k);
                    if (lineColor[idx] == 0 && k < part.lineColor.length) {
                        lineColor[idx] = part.lineColor[k];
                    }
                    if (segEnds[idx] == null && k < part.segEnds.length
                            && part.segEnds[k] != null) {
                        segEnds[idx] = part.segEnds[k];
                        keyword[idx] = part.keyword[k];
                        keywordColor[idx] = part.keywordColor[k];
                    }
                }
            }
        }
    }

    /** A complete result back to the JSON shape parse() reads, for the disk cache. */
    private static String serialize(Result r, List<LyricLine> lines) throws Exception {
        JSONObject root = new JSONObject();
        root.put("v", 2);
        root.put("palette", new JSONObject()
                .put("primary", hexOf(r.primary)).put("accent", hexOf(r.accent)));
        JSONArray arr = new JSONArray();
        for (int i = 0; i < lines.size(); i++) {
            JSONObject entry = new JSONObject();
            entry.put("color", hexOf(r.lineColor[i]));
            JSONArray segs = new JSONArray();
            JSONArray keys = new JSONArray();
            int[] ends = r.segEnds[i];
            if (ends != null) {
                int from = 0;
                for (int k = 0; k < ends.length; k++) {
                    segs.put(lines.get(i).text.substring(from, ends[k]));
                    from = ends[k];
                    if (r.keyword[i] != null && k < r.keyword[i].length && r.keyword[i][k]) {
                        keys.put(new JSONObject().put("i", k)
                                .put("color", hexOf(r.keywordColor[i] == null
                                        || k >= r.keywordColor[i].length
                                        ? 0 : r.keywordColor[i][k])));
                    }
                }
            }
            entry.put("segments", segs);
            entry.put("keywords", keys);
            arr.put(entry);
        }
        root.put("lines", arr);
        return root.toString();
    }

    private static String hexOf(int argb) {
        return argb == 0 ? "" : String.format("#%06X", argb & 0xffffff);
    }

    /**
     * Folia's REASONING_SUPPRESSION_ATTEMPTS ladder (AGPL-3.0): how to ask an
     * OpenAI-compatible endpoint not to think, walked until something is accepted. A 400
     * is the only answer that moves down a rung; anything else is the endpoint's verdict.
     */
    private static String askModel(List<LyricLine> lines) throws Exception {
        String base = trim(Settings.AI_SEG_URL.get());
        while (base.endsWith("/")) base = base.substring(0, base.length() - 1);
        String url = base.endsWith("/chat/completions") ? base : base + "/chat/completions";
        String key = trim(Settings.AI_SEG_KEY.get());
        String model = trim(Settings.AI_SEG_MODEL.get());
        String[] headers = key.isEmpty()
                ? new String[0]
                : new String[]{"Authorization", "Bearer " + key};

        // Thinking switch on: no suppression, one plain request.
        // Off (default, as before): walk the suppression ladder - rung 0 Bailian/Qwen top-level
        // enable_thinking, rung 1 OpenAI's reasoning_effort, rung 2 vLLM/SGLang
        // chat-template kwargs, rung 3 nothing (and no response_format either,
        // for endpoints that reject that too).
        boolean thinking = Settings.AI_SEG_THINKING.on();
        int rungs = thinking ? 1 : 4;
        for (int rung = 0; rung < rungs; rung++) {
            JSONObject body = new JSONObject();
            body.put("model", model);
            body.put("temperature", 0);
            body.put("max_tokens", 8192);
            JSONArray messages = new JSONArray();
            messages.put(new JSONObject().put("role", "system").put("content", SYSTEM_PROMPT));
            messages.put(new JSONObject().put("role", "user").put("content", userPrompt(lines)));
            body.put("messages", messages);
            if (thinking || rung < 3) {
                body.put("response_format", new JSONObject().put("type", "json_object"));
            }
            if (!thinking && rung == 0) body.put("enable_thinking", false);
            if (!thinking && rung == 1) body.put("reasoning_effort", "none");
            if (!thinking && rung == 2) {
                body.put("chat_template_kwargs",
                        new JSONObject().put("enable_thinking", false));
            }
            Http.Raw reply = Http.postJson(url, "MCLyricAI", body.toString(),
                    10000, 60000, headers);
            if (reply.code == 400 && rung < rungs - 1) continue;
            if (!reply.ok()) return null;
            return contentOf(reply.text());
        }
        return null;
    }

    /** choices[0].message.content out of a chat-completions answer, or null. */
    private static String contentOf(String body) {
        try {
            JSONObject root = new JSONObject(body);
            JSONArray choices = root.optJSONArray("choices");
            if (choices == null || choices.length() == 0) return null;
            JSONObject message = choices.optJSONObject(0) == null
                    ? null : choices.optJSONObject(0).optJSONObject("message");
            String content = message == null ? null : message.optString("content", null);
            return content == null || content.trim().isEmpty() ? null : content;
        } catch (Throwable t) {
            return null;
        }
    }

    // ------------------------------------------------------------------ validation

    /**
     * Holds the model's answer to the lines it was asked about. A line whose segments do
     * not concatenate back to it exactly loses its split (and its keywords) but keeps its
     * colour; colours that do not parse, or are too dark to read on the lock screen, are
     * dropped or lifted. Null when nothing at all was usable.
     */
    static Result parse(String content, List<LyricLine> lines) {
        try {
            String text = content.trim();
            if (text.startsWith("```")) {
                text = text.replaceFirst("^```(?:json)?\\s*", "").replaceFirst("```\\s*$", "");
            }
            int from = text.indexOf('{'), to = text.lastIndexOf('}');
            if (from < 0 || to <= from) return null;
            JSONObject root = new JSONObject(text.substring(from, to + 1));
            JSONArray arr = root.optJSONArray("lines");
            if (arr == null) return null;

            int n = lines.size();
            int[][] segEnds = new int[n][];
            boolean[][] keyword = new boolean[n][];
            int[][] keywordColor = new int[n][];
            int[] lineColor = new int[n];
            boolean any = false;
            for (int i = 0; i < n && i < arr.length(); i++) {
                JSONObject entry = arr.optJSONObject(i);
                if (entry == null) continue;
                lineColor[i] = colour(entry.optString("color", null));
                if (lineColor[i] != 0) any = true;
                JSONArray segs = entry.optJSONArray("segments");
                if (segs == null || segs.length() == 0) continue;
                StringBuilder joined = new StringBuilder();
                int[] ends = new int[segs.length()];
                boolean ok = true;
                for (int k = 0; k < segs.length(); k++) {
                    String seg = segs.optString(k, null);
                    if (seg == null || seg.isEmpty()) {
                        ok = false;
                        break;
                    }
                    joined.append(seg);
                    ends[k] = joined.length();
                }
                if (!ok || !joined.toString().equals(lines.get(i).text)) continue;
                segEnds[i] = ends;
                boolean[] marks = new boolean[ends.length];
                int[] markColors = new int[ends.length];
                JSONArray keys = entry.optJSONArray("keywords");
                int marked = 0;
                if (keys != null) {
                    for (int k = 0; k < keys.length() && marked < 3; k++) {
                        // Current shape {"i":idx,"color":"#RRGGBB"}; the old cache's
                        // bare indexes still parse, colourless (accent fallback).
                        JSONObject ko = keys.optJSONObject(k);
                        int idx = ko != null ? ko.optInt("i", -1) : keys.optInt(k, -1);
                        if (idx < 0 || idx >= ends.length || marks[idx]) continue;
                        int segFrom = idx == 0 ? 0 : ends[idx - 1];
                        String seg = lines.get(i).text.substring(segFrom, ends[idx]);
                        if (isFunctionWord(seg)) continue;
                        marks[idx] = true;
                        if (ko != null) markColors[idx] = colour(ko.optString("color", null));
                        marked++;
                    }
                }
                keyword[i] = marks;
                keywordColor[i] = markColors;
                any = true;
            }
            int primary = 0, accent = 0;
            JSONObject palette = root.optJSONObject("palette");
            if (palette != null) {
                primary = colour(palette.optString("primary", null));
                accent = colour(palette.optString("accent", null));
            }
            if (primary != 0 || accent != 0) any = true;
            return any ? new Result(segEnds, keyword, keywordColor, lineColor,
                    primary, accent) : null;
        } catch (Throwable t) {
            return null;
        }
    }

    /** Function words/pronouns a keyword must never be, however the model marks them. */
    private static final java.util.Set<String> FUNCTION_WORDS = new HashSet<>(
            java.util.Arrays.asList(
                    "\u7684", "\u4e86", "\u662f", "\u6211", "\u4f60", "\u4ed6", "\u5979", "\u5b83", "\u8fd9", "\u90a3", "\u548c", "\u4e0e", "\u5728",
                    "\u6709", "\u4e0d", "\u6ca1", "\u5c31", "\u90fd", "\u4e5f", "\u8fd8", "\u53c8", "\u628a", "\u88ab", "\u8ba9", "\u7ed9", "\u5bf9",
                    "\u4ece", "\u5230", "\u4e3a", "\u7740", "\u8fc7", "\u5417", "\u5462", "\u5427", "\u554a", "\u5440", "\u54e6", "\u55ef", "\u4e4b",
                    "\u5176", "\u800c", "\u53ca", "\u6216", "\u4f46", "\u5374", "\u82e5", "\u5982", "\u6211\u7684", "\u4f60\u7684", "\u4ed6\u7684",
                    "\u5979\u7684", "\u6211\u4eec", "\u4f60\u4eec", "\u4ed6\u4eec", "\u5979\u4eec", "\u5b83\u4eec", "\u8fd9\u4e2a", "\u90a3\u4e2a",
                    "\u4e00\u4e2a", "\u4ec0\u4e48", "\u600e\u4e48", "\u4e3a\u4ec0\u4e48",
                    "the", "a", "an", "is", "are", "was", "were", "i", "you", "he", "she",
                    "it", "we", "they", "me", "my", "your", "and", "or", "but", "of",
                    "to", "in", "on", "at", "for", "with", "be", "am", "do", "did"));

    private static boolean isFunctionWord(String seg) {
        String t = seg.trim().replaceAll("^[\\p{Punct}\\s]+|[\\p{Punct}\\s]+$", "");
        return FUNCTION_WORDS.contains(t) || FUNCTION_WORDS.contains(t.toLowerCase());
    }

    /** "#RGB"/"#RRGGBB" to ARGB, lifted toward white until it reads on a dark screen. */
    private static int colour(String hex) {
        if (hex == null) return 0;
        String s = hex.trim();
        if (s.startsWith("#")) s = s.substring(1);
        try {
            int rgb;
            if (s.length() == 3) {
                int r = Integer.parseInt(s.substring(0, 1), 16);
                int g = Integer.parseInt(s.substring(1, 2), 16);
                int b = Integer.parseInt(s.substring(2, 3), 16);
                rgb = (r * 17 << 16) | (g * 17 << 8) | (b * 17);
            } else if (s.length() == 6) {
                rgb = Integer.parseInt(s, 16);
            } else {
                return 0;
            }
            int r = (rgb >> 16) & 0xff, g = (rgb >> 8) & 0xff, b = rgb & 0xff;
            // Perceived luminance; below the floor the colour is mixed toward white until
            // it clears it, keeping its hue. The lock screen behind it is dark.
            for (int step = 0; step < 8; step++) {
                double lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
                if (lum >= 0.45) break;
                r += (255 - r) / 3;
                g += (255 - g) / 3;
                b += (255 - b) / 3;
            }
            return 0xff000000 | (r << 16) | (g << 8) | b;
        } catch (Throwable t) {
            return 0;
        }
    }

    // ------------------------------------------------------------------ applying

    /**
     * The lines as they should be drawn with this answer: copies carrying the colouring
     * data, and - for a line with no word timing of its own - syllable times spread over
     * the line by segment length, so the existing word sweep has something to sweep. A
     * line that already has word timing keeps it untouched; only colour is added.
     */
    static List<LyricLine> decorate(List<LyricLine> raw, Result result) {
        List<LyricLine> out = new ArrayList<>(raw.size());
        for (int i = 0; i < raw.size(); i++) {
            LyricLine l = raw.get(i);
            int[] ends = i < result.segEnds.length ? result.segEnds[i] : null;
            int[] sylStart = l.sylStart, sylEnd = l.sylEnd, charEnd = l.charEnd;
            if (!l.hasWords() && ends != null && ends.length > 1 && l.end > l.start) {
                int chars = Math.max(1, l.text.length());
                // The line's end is often the next line's start; a long instrumental gap
                // would make the sweep crawl, so the singing is given at most ~500ms a
                // character of it.
                int span = Math.min(l.end - l.start, Math.max(1200, chars * 500));
                sylStart = new int[ends.length];
                sylEnd = new int[ends.length];
                charEnd = ends.clone();
                int from = 0;
                for (int k = 0; k < ends.length; k++) {
                    sylStart[k] = l.start + span * from / chars;
                    sylEnd[k] = l.start + span * ends[k] / chars;
                    if (sylEnd[k] <= sylStart[k]) sylEnd[k] = sylStart[k] + 1;
                    from = ends[k];
                }
            }
            LyricLine copy = new LyricLine(l.text, l.translation, l.roma, l.start, l.end,
                    l.opposite, sylStart, sylEnd, charEnd);
            copy.copyBackgrounds(l);
            copy.aiSegEnds = ends;
            copy.aiKeyword = i < result.keyword.length ? result.keyword[i] : null;
            copy.aiKeywordColor = i < result.keywordColor.length
                    ? result.keywordColor[i] : null;
            copy.aiColor = i < result.lineColor.length ? result.lineColor[i] : 0;
            copy.aiPrimary = result.primary;
            copy.aiAccent = result.accent;
            out.add(copy);
        }
        return out;
    }

    // ------------------------------------------------------------------ disk cache

    private static File cacheDir() {
        if (Main.sAppCtx == null) return null;
        File dir = new File(Main.sAppCtx.getFilesDir(), "aiseg");
        if (!dir.isDirectory()) dir.mkdirs();
        return dir;
    }

    private static Result readDisk(String hash, List<LyricLine> lines) {
        try {
            File dir = cacheDir();
            if (dir == null) return null;
            File f = new File(dir, hash + ".json");
            if (!f.isFile()) return null;
            String json = new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
            // Pre-v2 cache entries carry the old prompt's single-accent answer;
            // treat them as a miss so every song is re-asked once, in chunks.
            if (!json.contains("\"v\":2")) return null;
            return parse(json, lines);
        } catch (Throwable t) {
            return null;
        }
    }

    private static void writeDisk(String hash, String json) {
        try {
            File dir = cacheDir();
            if (dir == null) return;
            Files.write(new File(dir, hash + ".json").toPath(),
                    json.getBytes(StandardCharsets.UTF_8));
        } catch (Throwable ignored) {
        }
    }
}

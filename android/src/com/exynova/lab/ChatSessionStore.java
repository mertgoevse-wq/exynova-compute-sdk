package com.exynova.lab;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

public final class ChatSessionStore {
    public static final class ChatTurn {
        public String role;   // "user" or "assistant"
        public String text;
        public String meta;
        public boolean vision;

        public ChatTurn(String role, String text, String meta, boolean vision) {
            this.role = role;
            this.text = text;
            this.meta = meta;
            this.vision = vision;
        }
    }

    public static final class ChatSession {
        public final String id;
        public String title;
        public long updatedAt;
        public final List<ChatTurn> turns = new ArrayList<>();

        public ChatSession(String id, String title, long updatedAt) {
            this.id = id;
            this.title = title;
            this.updatedAt = updatedAt;
        }
    }

    private static final String FILE_NAME = "chat_sessions_v1.json";
    private static final int MAX_SESSIONS = 30;
    private static final int MAX_TURNS_PER_SESSION = 30;

    private final File storageFile;
    private final List<ChatSession> sessions = new ArrayList<>();

    public ChatSessionStore(File filesDir) {
        this.storageFile = new File(filesDir, FILE_NAME);
        load();
    }

    public synchronized List<ChatSession> getSessions() {
        return new ArrayList<>(sessions);
    }

    public synchronized ChatSession createNewSession() {
        ChatSession s = new ChatSession(UUID.randomUUID().toString(), "Neuer Chat", System.currentTimeMillis());
        sessions.add(0, s);
        trimAndSave();
        return s;
    }

    public synchronized void deleteSession(String id) {
        sessions.removeIf(s -> s.id.equals(id));
        save();
    }

    public synchronized void recordTurn(ChatSession session, String role, String text, String meta, boolean vision) {
        if (session == null) return;
        session.turns.add(new ChatTurn(role, text, meta == null ? "" : meta, vision));
        if ("user".equals(role) && ("Neuer Chat".equals(session.title) || session.title.isEmpty())) {
            String clean = text.replace("\n", " ").trim();
            session.title = clean.length() > 36 ? clean.substring(0, 35) + "…" : (clean.isEmpty() ? "Chat" : clean);
        }
        while (session.turns.size() > MAX_TURNS_PER_SESSION) {
            session.turns.remove(0);
        }
        session.updatedAt = System.currentTimeMillis();
        sessions.remove(session);
        sessions.add(0, session);
        trimAndSave();
    }

    public synchronized void touchAndSave(ChatSession session) {
        if (session == null) return;
        session.updatedAt = System.currentTimeMillis();
        save();
    }

    /**
     * Build a bounded ChatML multi-turn prompt so earlier turns share exact prefix tokens
     * and trigger KV-cache prefix reuse in LlmEngine.
     */
    public static String buildChatMlPrompt(ChatSession session, String modelFileName,
                                           String skillsPromptExtra, int maxPromptChars) {
        String name = modelFileName == null ? "" : modelFileName;
        if (name.startsWith("stories")) {
            // Raw completion models take just the latest user text
            for (int i = session.turns.size() - 1; i >= 0; i--) {
                if ("user".equals(session.turns.get(i).role)) {
                    return session.turns.get(i).text;
                }
            }
            return "";
        }

        String sys = "Du bist ExyNova, ein präziser, faktentreuer deutscher KI-Assistent lokal auf einem Samsung Galaxy A56 (Exynos 1580). "
                + "Antworte direkt, knapp und sachlich in der Sprache der Frage, ohne Füllwörter oder Ausschweifungen. "
                + "Bei Fakten-, Rechen- oder Logikfragen nenne zuerst unmittelbar das exakte Ergebnis.";
        if (skillsPromptExtra != null && !skillsPromptExtra.trim().isEmpty()) {
            sys += "\nAktive Hinweise:\n" + skillsPromptExtra.trim();
        }
        String header = "<|im_start|>system\n" + sys + "<|im_end|>\n";

        List<String> formatted = new ArrayList<>();
        for (ChatTurn t : session.turns) {
            if (t.text == null || t.text.trim().isEmpty()) continue;
            String block = "<|im_start|>" + t.role + "\n" + t.text.trim() + "<|im_end|>\n";
            formatted.add(block);
        }

        int startIdx = 0;
        int totalLen = header.length();
        for (int i = formatted.size() - 1; i >= 0; i--) {
            if (totalLen + formatted.get(i).length() > maxPromptChars && i < formatted.size() - 1) {
                startIdx = i + 1;
                break;
            }
            totalLen += formatted.get(i).length();
        }

        StringBuilder sb = new StringBuilder(header);
        for (int i = startIdx; i < formatted.size(); i++) {
            sb.append(formatted.get(i));
        }
        sb.append("<|im_start|>assistant\n");
        return sb.toString();
    }

    private void trimAndSave() {
        while (sessions.size() > MAX_SESSIONS) {
            sessions.remove(sessions.size() - 1);
        }
        save();
    }

    private void load() {
        sessions.clear();
        if (!storageFile.isFile()) return;
        try (FileInputStream fis = new FileInputStream(storageFile)) {
            byte[] buf = new byte[(int) Math.min(storageFile.length(), 2 * 1024 * 1024)];
            int read = fis.read(buf);
            if (read <= 0) return;
            JSONArray arr = new JSONArray(new String(buf, 0, read, StandardCharsets.UTF_8));
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                ChatSession s = new ChatSession(
                        o.optString("id", UUID.randomUUID().toString()),
                        o.optString("title", "Chat"),
                        o.optLong("updatedAt", System.currentTimeMillis()));
                JSONArray tArr = o.optJSONArray("turns");
                if (tArr != null) {
                    for (int k = 0; k < tArr.length(); k++) {
                        JSONObject to = tArr.getJSONObject(k);
                        s.turns.add(new ChatTurn(
                                to.optString("role", "user"),
                                to.optString("text", ""),
                                to.optString("meta", ""),
                                to.optBoolean("vision", false)));
                    }
                }
                sessions.add(s);
            }
        } catch (Throwable ignored) {
        }
    }

    public synchronized void save() {
        try {
            JSONArray arr = new JSONArray();
            for (ChatSession s : sessions) {
                JSONObject o = new JSONObject();
                o.put("id", s.id);
                o.put("title", s.title);
                o.put("updatedAt", s.updatedAt);
                JSONArray tArr = new JSONArray();
                for (ChatTurn t : s.turns) {
                    JSONObject to = new JSONObject();
                    to.put("role", t.role);
                    to.put("text", t.text);
                    to.put("meta", t.meta);
                    to.put("vision", t.vision);
                    tArr.put(to);
                }
                o.put("turns", tArr);
                arr.put(o);
            }
            try (FileWriter fw = new FileWriter(storageFile)) {
                fw.write(arr.toString());
            }
        } catch (Throwable ignored) {
        }
    }
}

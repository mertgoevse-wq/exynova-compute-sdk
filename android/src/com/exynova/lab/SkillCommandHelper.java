package com.exynova.lab;

import java.util.Locale;

/**
 * Local /slash and \backslash command dispatcher for ExyNova Studio Android Chat.
 */
public final class SkillCommandHelper {
    public static final class ParsedCommand {
        public final String command;
        public final String arg;

        public ParsedCommand(String command, String arg) {
            this.command = command;
            this.arg = arg;
        }
    }

    private SkillCommandHelper() {}

    public static ParsedCommand parse(String rawInput) {
        if (rawInput == null) return null;
        String trimmed = rawInput.trim();
        if (trimmed.length() < 2) return null;
        char first = trimmed.charAt(0);
        if (first != '/' && first != '\\') return null;
        String rest = trimmed.substring(1).trim();
        if (rest.isEmpty()) return null;
        int space = rest.indexOf(' ');
        String cmd = (space > 0 ? rest.substring(0, space) : rest).toLowerCase(Locale.US);
        String arg = space > 0 ? rest.substring(space + 1).trim() : "";
        return new ParsedCommand(cmd, arg);
    }

    public static String helpText() {
        return "Verfügbare Befehle (/ oder \\):\n"
                + "• /help — Zeigt alle Chat- & Hardware-Befehle\n"
                + "• /npu — Öffnet das ENN /dev/vertex10 Vision-Studio\n"
                + "• /bench — Führt die Hardware- & Spiele-Tabs aus\n"
                + "• /system — Öffnet Modelle, Skills & Honest BLK-05 Telemetrie\n"
                + "• /vibe <Prompt> — Code/HTML-Fokus für den lokalen Chat\n"
                + "• /clear — Startet eine neue Chat-Session";
    }
}

package com.exynova.lab;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.Locale;

/**
 * Security containment helpers for ExyNova Studio:
 * - Canonical directory containment for Intent/JNI model & NNC paths
 * - ChatML special-token sanitization for user prompts
 * - HTTPS URL enforcement & SHA-256 verification for model downloads
 */
public final class PathSafetyGuard {
    private PathSafetyGuard() {}

    public static String resolveContainedPath(String rawPath, File... allowedRoots) {
        if (rawPath == null || rawPath.trim().isEmpty()) {
            return "";
        }
        try {
            File candidate = new File(rawPath.trim()).getCanonicalFile();
            if (!candidate.isFile()) {
                return "";
            }
            for (File root : allowedRoots) {
                if (root == null) continue;
                String rootCanon = root.getCanonicalPath();
                String candCanon = candidate.getPath();
                if (candCanon.equals(rootCanon) || candCanon.startsWith(rootCanon + File.separator)) {
                    return candCanon;
                }
            }
        } catch (Exception ignored) {
        }
        return "";
    }

    public static File resolveContainedFileName(String nameOrRel, File... allowedRoots) {
        if (nameOrRel == null || nameOrRel.trim().isEmpty()) {
            return null;
        }
        for (File root : allowedRoots) {
            if (root == null) continue;
            try {
                File candidate = new File(root, nameOrRel.trim()).getCanonicalFile();
                String rootCanon = root.getCanonicalPath();
                if (candidate.getPath().startsWith(rootCanon + File.separator) && candidate.isFile()) {
                    return candidate;
                }
            } catch (Exception ignored) {
            }
        }
        return null;
    }

    public static String sanitizeChatInput(String userText) {
        if (userText == null) return "";
        return userText
                .replace("<|im_start|>", "[im_start]")
                .replace("<|im_end|>", "[im_end]")
                .replace("<|endoftext|>", "[endoftext]");
    }

    public static boolean isAllowedHttpsUrl(String url) {
        if (url == null) return false;
        String lower = url.trim().toLowerCase(Locale.US);
        return lower.startsWith("https://");
    }

    public static String sha256Hex(File file) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] buf = new byte[32768];
        try (InputStream in = new FileInputStream(file)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                md.update(buf, 0, n);
            }
        }
        byte[] digest = md.digest();
        StringBuilder sb = new StringBuilder(digest.length * 2);
        for (byte b : digest) {
            sb.append(String.format(Locale.US, "%02x", b & 0xff));
        }
        return sb.toString();
    }
}

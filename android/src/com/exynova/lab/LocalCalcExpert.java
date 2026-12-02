package com.exynova.lab;

import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Deterministic calculator expert for the small-model mesh.
 *
 * <p>A 3B model quantized to Q4_0 can confidently answer {@code 12 * 8 = 100}.
 * Instead of trusting that, this expert detects an <em>explicit</em> arithmetic
 * question, computes the exact result with IEEE-754 doubles, and returns a
 * grounding line that the LLM may only format.
 *
 * <p>It is deliberately narrow, because a false positive injects a wrong number
 * into an unrelated answer. It only fires when:
 * <ul>
 *   <li>an arithmetic intent word is present ({@code mal}, {@code plus},
 *       {@code minus}, {@code geteilt durch}, or an explicit {@code rechne /
 *       berechne / wie viel / ergebnis / = / ?} for {@code * + /});</li>
 *   <li>neither operand uses a dot (so versions, dates and German thousands
 *       like {@code 1.299,00} are rejected);</li>
 *   <li>the text contains no version/OS markers ({@code Windows 11 x64});</li>
 *   <li>a four-digit year range such as {@code 2024-2025} is not treated as
 *       subtraction.</li>
 * </ul>
 * When any condition is unclear it returns {@code null} and the LLM answers
 * alone, so this expert never invents a result.
 */
public final class LocalCalcExpert {

    private static final Pattern BINARY = Pattern.compile(
            "(?<![\\w.])(-?\\d{1,7}(?:,\\d{1,4})?)\\s*"
                    + "(mal|plus|minus|geteilt\\s+durch|\\*|\\+|/)\\s*"
                    + "(-?\\d{1,7}(?:,\\d{1,4})?)(?![\\w.])",
            Pattern.CASE_INSENSITIVE);

    private static final Pattern ARITH_INTENT = Pattern.compile(
            "rechne|berechne|wie\\s*viel|wieviel|ergebnis|summe|produkt|quotient|=|\\?",
            Pattern.CASE_INSENSITIVE);

    private static final Pattern OPERAND_DOT = Pattern.compile("\\d\\.\\d");

    private static final Pattern VERSION_MARKER = Pattern.compile(
            "windows|x64|x86|arm|android|version|ios|treiber|driver|modell\\s*nr",
            Pattern.CASE_INSENSITIVE);

    private LocalCalcExpert() {}

    /** Returns a grounding sentence, or null when the question is not unambiguous arithmetic. */
    public static String hintFor(String question) {
        if (question == null) return null;
        String q = question.trim();
        if (q.isEmpty() || q.length() > 200) return null;
        if (VERSION_MARKER.matcher(q).find()) return null;
        if (OPERAND_DOT.matcher(q).find()) return null;  // version / date / thousands

        Matcher m = BINARY.matcher(q);
        if (!m.find()) return null;

        String op = m.group(2).toLowerCase(Locale.ROOT).trim();
        boolean explicitWord = op.equals("mal") || op.equals("plus")
                || op.equals("minus") || op.startsWith("geteilt");
        if (!explicitWord && !ARITH_INTENT.matcher(q).find()) return null;

        long aRaw;
        long bRaw;
        boolean aFrac = m.group(1).contains(",");
        boolean bFrac = m.group(3).contains(",");
        double a;
        double b;
        try {
            a = parse(m.group(1));
            b = parse(m.group(3));
            aRaw = aFrac ? Long.MIN_VALUE : Math.round(a);
            bRaw = bFrac ? Long.MIN_VALUE : Math.round(b);
        } catch (NumberFormatException e) {
            return null;
        }

        // A year range is not subtraction: 2024-2025, 1999-2001.
        if (op.equals("minus") || op.equals("-")) {
            if (isYear(aRaw) && isYear(bRaw)) return null;
        }

        double result;
        String symbol;
        if (op.equals("mal")) {
            result = a * b;
            symbol = "*";
        } else if (op.equals("plus")) {
            result = a + b;
            symbol = "+";
        } else if (op.equals("minus")) {
            result = a - b;
            symbol = "-";
        } else if (op.equals("geteilt durch")) {
            if (b == 0.0) return null;
            result = a / b;
            symbol = "/";
        } else if (op.equals("*") || op.equals("+") || op.equals("/")) {
            if (op.equals("/") && b == 0.0) return null;
            result = op.equals("*") ? a * b : (op.equals("+") ? a + b : a / b);
            symbol = op;
        } else {
            return null;
        }
        if (Double.isNaN(result) || Double.isInfinite(result)) return null;

        return String.format(Locale.US,
                "Taschenrechner-Experte (deterministisch, unabhaengig vom LLM): %s %s %s = %s. "
                        + "Uebernimm dieses Ergebnis exakt; rechne nicht neu.",
                format(a), symbol, format(b), format(result));
    }

    private static boolean isYear(long v) {
        return v >= 1900L && v <= 2099L;
    }

    private static double parse(String raw) {
        return Double.parseDouble(raw.replace(',', '.'));
    }

    private static String format(double v) {
        if (Math.abs(v - Math.rint(v)) < 1e-9 && Math.abs(v) < 1e15) {
            return String.valueOf((long) Math.rint(v));
        }
        String s = String.format(Locale.US, "%.6f", v);
        while (s.endsWith("0")) s = s.substring(0, s.length() - 1);
        if (s.endsWith(".")) s = s.substring(0, s.length() - 1);
        return s;
    }
}

package com.exynova.lab;

import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Deterministic calculator expert for the small-model mesh.
 *
 * <p>A 3B model quantized to Q4_0 can confidently answer {@code 12 * 8 = 100}.
 * Instead of trusting that, this expert detects a simple binary arithmetic
 * question, computes the exact result with IEEE-754 doubles, and returns a
 * grounding line that the LLM may only format. It is deliberately narrow:
 * one operator, two numeric operands, no expression evaluation, no units.
 * When it cannot prove the answer it returns {@code null} and the LLM answers
 * alone, so the expert never invents a result.
 */
public final class LocalCalcExpert {

    private static final Pattern BINARY = Pattern.compile(
            "(-?\\d{1,9}(?:[.,]\\d{1,6})?)\\s*"
                    + "(mal|\\*|x|×|plus|\\+|minus|-|geteilt\\s+durch|durch|/|÷)\\s*"
                    + "(-?\\d{1,9}(?:[.,]\\d{1,6})?)",
            Pattern.CASE_INSENSITIVE);

    private LocalCalcExpert() {}

    /** Returns a grounding sentence, or null when the question is not simple arithmetic. */
    public static String hintFor(String question) {
        if (question == null || question.length() > 400) return null;
        Matcher m = BINARY.matcher(question);
        if (!m.find()) return null;
        double a;
        double b;
        try {
            a = parse(m.group(1));
            b = parse(m.group(3));
        } catch (NumberFormatException e) {
            return null;
        }
        String op = m.group(2).toLowerCase(Locale.ROOT).trim();
        double result;
        String symbol;
        if (op.equals("mal") || op.equals("*") || op.equals("x") || op.equals("×")) {
            result = a * b;
            symbol = "*";
        } else if (op.equals("plus") || op.equals("+")) {
            result = a + b;
            symbol = "+";
        } else if (op.equals("minus") || op.equals("-")) {
            result = a - b;
            symbol = "-";
        } else if (op.equals("/") || op.equals("÷") || op.startsWith("geteilt") || op.equals("durch")) {
            if (b == 0.0) return null;
            result = a / b;
            symbol = "/";
        } else {
            return null;
        }
        if (Double.isNaN(result) || Double.isInfinite(result)) return null;
        return String.format(Locale.US,
                "Taschenrechner-Experte (deterministisch, unabhaengig vom LLM): %.10g %s %.10g = %s. "
                        + "Uebernimm dieses Ergebnis exakt; rechne nicht neu.",
                a, symbol, b, format(result));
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

use similar::TextDiff;

pub fn generate_diff(original_code: &str, modified_code: &str, file_name: &str) -> String {
    let diff = TextDiff::from_lines(original_code, modified_code);
    diff.unified_diff()
        .context_radius(3)
        .header(&format!("a/{file_name}"), &format!("b/{file_name}"))
        .to_string()
}

pub fn apply_line_fix(
    original_code: &str,
    target_line: usize,
    replacement_line: &str,
    file_name: &str,
) -> (String, String) {
    let mut lines: Vec<&str> = original_code.lines().collect();
    if target_line >= 1 && target_line <= lines.len() {
        lines[target_line - 1] = replacement_line;
        let patched_code = lines.join("\n");
        let diff = generate_diff(original_code, &patched_code, file_name);
        (patched_code, diff)
    } else {
        (original_code.to_string(), String::new())
    }
}

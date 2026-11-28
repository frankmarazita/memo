use std::sync::LazyLock;

use regex::Regex;

static SENTENCE_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[.!?…]+["'”’)\]]*\s+|\n+"#).expect("valid regex"));

/// Accumulates streamed text and releases it a sentence at a time.
///
/// A boundary needs trailing whitespace, so "3.5" or a chunk ending in "."
/// isn't split until more text confirms it.
#[derive(Default)]
pub struct SentenceBuffer {
    text: String,
}

impl SentenceBuffer {
    pub fn add(&mut self, chunk: &str) -> Vec<String> {
        self.text.push_str(chunk);
        let mut sentences = Vec::new();
        let mut start = 0;
        for found in SENTENCE_END.find_iter(&self.text) {
            let sentence = self.text[start..found.end()].trim();
            if !sentence.is_empty() {
                sentences.push(sentence.to_owned());
            }
            start = found.end();
        }
        self.text.drain(..start);
        sentences
    }

    pub fn flush(&mut self) -> String {
        let rest = self.text.trim().to_owned();
        self.text.clear();
        rest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_whitespace_after_punctuation() {
        let mut buf = SentenceBuffer::default();
        assert!(buf.add("Pi is 3.").is_empty());
        assert_eq!(buf.add("14. Next"), ["Pi is 3.14."]);
        assert_eq!(
            buf.add(" \"Quoted!\" she said.\nNew line"),
            ["Next \"Quoted!\"", "she said."]
        );
        assert_eq!(buf.flush(), "New line");
        assert_eq!(buf.flush(), "");
    }
}

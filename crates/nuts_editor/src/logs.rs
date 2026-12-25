use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub at: Duration,
    pub level: LogLevel,
    pub message: String,
}

impl LogEntry {
    pub fn seconds(&self) -> f32 {
        self.at.as_secs_f32()
    }
}

/// In-editor console log. Terminal logging still goes through the `log` crate.
pub struct EditorLog {
    started: Instant,
    entries: VecDeque<LogEntry>,
}

impl EditorLog {
    const MAX_ENTRIES: usize = 1000;

    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            entries: VecDeque::new(),
        }
    }

    pub fn info(&mut self, message: impl Into<String>) {
        self.push(LogLevel::Info, message.into());
    }

    pub fn warn(&mut self, message: impl Into<String>) {
        self.push(LogLevel::Warn, message.into());
    }

    pub fn error(&mut self, message: impl Into<String>) {
        self.push(LogLevel::Error, message.into());
    }

    fn push(&mut self, level: LogLevel, message: String) {
        log::log!(
            match level {
                LogLevel::Info => log::Level::Info,
                LogLevel::Warn => log::Level::Warn,
                LogLevel::Error => log::Level::Error,
            },
            "{message}"
        );

        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(LogEntry {
            at: self.started.elapsed(),
            level,
            message,
        });
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &LogEntry> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

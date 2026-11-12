//! Backend-neutral, explicit module execution targets; this is not an automatic scheduler.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExecutionTarget {
    #[default]
    Inherit,
    Cpu,
    /// Physical Vulkan enumeration index, never a model-name-based affinity hint.
    Vulkan(usize),
}

impl std::str::FromStr for ExecutionTarget {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let value = raw.trim().to_ascii_lowercase();
        match value.as_str() {
            "inherit" => Ok(Self::Inherit),
            "cpu" => Ok(Self::Cpu),
            _ => value
                .strip_prefix("vulkan:")
                .or_else(|| value.strip_prefix("vulkan"))
                .filter(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|index| index.parse().ok())
                .map(Self::Vulkan)
                .ok_or_else(|| format!("expected inherit, cpu, or vulkan:N (got {raw:?})")),
        }
    }
}

impl std::fmt::Display for ExecutionTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inherit => f.write_str("inherit"),
            Self::Cpu => f.write_str("cpu"),
            Self::Vulkan(index) => write!(f, "vulkan:{index}"),
        }
    }
}

impl super::ConfigValue for ExecutionTarget {
    fn parse_set(raw: &str) -> Result<Self, String> {
        raw.parse()
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

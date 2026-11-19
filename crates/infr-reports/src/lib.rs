//! Shared `.m4b` / `.m4e` codec and validation for CLI, APP and service callers.
//! This crate neither uploads a report nor changes its existing wire format.
pub mod submission;
pub mod submission_validation;

pub fn new_identity() -> anyhow::Result<serde_json::Value> {
    let now = chrono::Utc::now();
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|e| anyhow::anyhow!("report entropy: {e}"))?;
    let nonce = random
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(serde_json::json!({
        "id":format!("{}-{nonce}", now.format("%Y%m%dT%H%M%S%.3fZ")),
        "created_at_utc":now.to_rfc3339_opts(chrono::SecondsFormat::Millis,true)
    }))
}

pub fn encode_validated(
    kind: submission::Kind,
    payload: &serde_json::Value,
) -> anyhow::Result<String> {
    submission_validation::validate(kind.as_str(), payload)?;
    let encoded = submission::encode(kind, payload)?;
    // The same strict decoder used by existing entry points also checks summary/header parity.
    submission::decode(&encoded)?;
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    #[test]
    fn hardware_probe_numbers_preserve_their_f64_value() {
        let raw = br#"{"probe":1254.6457178471157}"#;
        let one = super::submission_validation::parse_json(raw).unwrap();
        let encoded = serde_json::to_vec(&one).unwrap();
        let two = super::submission_validation::parse_json(&encoded).unwrap();
        assert_eq!(one, two);
        assert_eq!(
            one["probe"].as_f64().unwrap().to_bits(),
            1254.6457178471157_f64.to_bits()
        );
    }
}

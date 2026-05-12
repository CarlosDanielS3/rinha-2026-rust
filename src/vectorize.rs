use std::collections::HashMap;
use serde::Deserialize;

const MAX_AMOUNT: f32 = 10000.0;
const MAX_INSTALLMENTS: f32 = 12.0;
const AMOUNT_VS_AVG_RATIO: f32 = 10.0;
const MAX_MINUTES: f32 = 1440.0;
const MAX_KM: f32 = 1000.0;
const MAX_TX_COUNT_24H: f32 = 20.0;
const MAX_MERCHANT_AVG_AMOUNT: f32 = 10000.0;

#[derive(Deserialize)]
pub struct TransactionPayload {
    pub transaction: Transaction,
    pub customer: Customer,
    pub merchant: Merchant,
    pub terminal: Terminal,
    pub last_transaction: Option<LastTransaction>,
}

#[derive(Deserialize)]
pub struct Transaction {
    pub amount: f64,
    pub installments: f64,
    pub requested_at: String,
}

#[derive(Deserialize)]
pub struct Customer {
    pub avg_amount: f64,
    pub tx_count_24h: f64,
    pub known_merchants: Vec<String>,
}

#[derive(Deserialize)]
pub struct Merchant {
    pub id: String,
    pub mcc: String,
    pub avg_amount: f64,
}

#[derive(Deserialize)]
pub struct Terminal {
    pub is_online: bool,
    pub card_present: bool,
    pub km_from_home: f64,
}

#[derive(Deserialize)]
pub struct LastTransaction {
    pub timestamp: String,
    pub km_from_current: f64,
}

#[inline(always)]
fn clamp01(x: f32) -> f32 {
    if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x }
}

/// Fast ISO 8601 timestamp parser — extracts hour, day-of-week, and epoch millis
/// without constructing Date objects. Format: "2025-01-15T14:30:00Z" or with offset.
#[inline]
fn parse_timestamp(s: &str) -> (u32, u32, i64) {
    let b = s.as_bytes();
    // Parse year, month, day, hour, minute, second directly
    let year = parse_u32(&b[0..4]);
    let month = parse_u32(&b[5..7]);
    let day = parse_u32(&b[8..10]);
    let hour = parse_u32(&b[11..13]);
    let minute = parse_u32(&b[14..16]);
    let second = parse_u32(&b[17..19]);

    // Days since epoch using a fast algorithm (Tomohiko Sakamoto)
    let y = if month <= 2 { year - 1 } else { year };
    let m = month;
    let era_day = days_from_civil(y, m, day);
    let epoch_secs = (era_day as i64) * 86400 + (hour as i64) * 3600 + (minute as i64) * 60 + (second as i64);
    let epoch_millis = epoch_secs * 1000;

    // Day of week: 0=Mon, 6=Sun (competition format)
    // epoch day 0 = 1970-01-01 = Thursday = 3 in Mon-based
    let dow = ((era_day + 3) % 7 + 7) % 7;

    (hour, dow as u32, epoch_millis)
}

#[inline(always)]
fn parse_u32(b: &[u8]) -> u32 {
    let mut v = 0u32;
    for &c in b {
        v = v * 10 + (c - b'0') as u32;
    }
    v
}

#[inline]
fn days_from_civil(y: u32, m: u32, d: u32) -> i32 {
    // Algorithm from Howard Hinnant
    let y = y as i32;
    let m = m as i32;
    let d = d as i32;
    let era: i32;
    let yoe: i32;
    let doy: i32;
    let doe: i32;

    let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    era = if y2 >= 0 { y2 / 400 } else { (y2 - 399) / 400 };
    yoe = y2 - era * 400;
    doy = (153 * m2 + 2) / 5 + d - 1;
    doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn vectorize(payload: &TransactionPayload, mcc_risk: &HashMap<String, f32>) -> [f32; 14] {
    let mut v = [0.0f32; 14];
    let tx = &payload.transaction;
    let cust = &payload.customer;
    let merch = &payload.merchant;
    let term = &payload.terminal;

    // dim 0: amount
    v[0] = clamp01(tx.amount as f32 / MAX_AMOUNT);

    // dim 1: installments
    v[1] = clamp01(tx.installments as f32 / MAX_INSTALLMENTS);

    // dim 2: amount_vs_avg
    v[2] = clamp01((tx.amount as f32 / cust.avg_amount as f32) / AMOUNT_VS_AVG_RATIO);

    // dim 3: hour_of_day (UTC), dim 4: day_of_week
    let (hour, dow, req_millis) = parse_timestamp(&tx.requested_at);
    v[3] = hour as f32 / 23.0;
    v[4] = dow as f32 / 6.0;

    // dims 5,6: last_transaction dependent
    match &payload.last_transaction {
        None => {
            v[5] = -1.0;
            v[6] = -1.0;
        }
        Some(last) => {
            let (_, _, last_millis) = parse_timestamp(&last.timestamp);
            let minutes_since = (req_millis - last_millis) as f32 / 60000.0;
            v[5] = clamp01(minutes_since / MAX_MINUTES);
            v[6] = clamp01(last.km_from_current as f32 / MAX_KM);
        }
    }

    // dim 7: km_from_home
    v[7] = clamp01(term.km_from_home as f32 / MAX_KM);

    // dim 8: tx_count_24h
    v[8] = clamp01(cust.tx_count_24h as f32 / MAX_TX_COUNT_24H);

    // dim 9: is_online
    v[9] = if term.is_online { 1.0 } else { 0.0 };

    // dim 10: card_present
    v[10] = if term.card_present { 1.0 } else { 0.0 };

    // dim 11: unknown_merchant
    v[11] = if cust.known_merchants.contains(&merch.id) { 0.0 } else { 1.0 };

    // dim 12: mcc_risk
    v[12] = mcc_risk.get(&merch.mcc).copied().unwrap_or(0.5);

    // dim 13: merchant_avg_amount
    v[13] = clamp01(merch.avg_amount as f32 / MAX_MERCHANT_AVG_AMOUNT);

    v
}

pub fn load_mcc_risk(path: &str) -> HashMap<String, f32> {
    let data = std::fs::read_to_string(path).expect("Failed to read mcc_risk.json");
    let map: HashMap<String, f32> = serde_json::from_str(&data).expect("Failed to parse mcc_risk.json");
    map
}

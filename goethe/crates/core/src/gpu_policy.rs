// GPU allow/deny policy stored in state.db.

use crate::hw;
use crate::placement;
use rusqlite::Connection;
use std::collections::HashSet;
use std::path::Path;

const DDL: &str = "CREATE TABLE IF NOT EXISTS gpu_policy_uuid (gpu_uuid TEXT PRIMARY KEY, denied INTEGER NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP);";

pub(crate) fn ensure_table(con: &Connection) -> rusqlite::Result<()> {
    con.execute_batch(DDL)
}

fn live_uuids() -> Vec<(u32, String)> {
    // Index and UUID of every GPU NVML sees now; empty without NVML.
    let Some(nvml) = crate::nvidia_driver::shared_nvml() else { return Vec::new() };
    (0..nvml.device_count().unwrap_or(0)).filter_map(|i| Some((i, nvml.device_by_index(i).ok()?.uuid().ok()?))).collect()
}

fn resolve(by_index: &[(u32, bool)], by_uuid: &[(String, bool)], live: &[(u32, String)]) -> HashSet<u32> {
    // A UUID row follows its GPU to whatever index it has now; an index row counts only where the GPU there has no UUID row.
    let has_uuid_row = |i: u32| live.iter().any(|(li, u)| *li == i && by_uuid.iter().any(|(bu, _)| bu == u));
    let from_uuid = by_uuid.iter().filter(|(_, d)| *d).filter_map(|(u, _)| live.iter().find(|(_, lu)| lu == u).map(|(i, _)| *i));
    let from_index = by_index.iter().filter(|(i, d)| *d && !has_uuid_row(*i)).map(|(i, _)| *i);
    from_uuid.chain(from_index).collect()
}

fn query<T>(con: &Connection, sql: &str, f: impl FnMut(&rusqlite::Row) -> rusqlite::Result<T>) -> Result<Vec<T>, String> {
    let mut stmt = con.prepare(sql).map_err(|e| e.to_string())?;
    let rows = stmt.query_map([], f).map_err(|e| e.to_string())?;
    rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
}

pub fn denied_set(con: &Connection) -> Result<HashSet<u32>, String> {
    // Denied GPU indices as NVML numbers them now: a deny made by UUID survives a reorder.
    let by_index = query(con, "SELECT gpu_index, denied FROM gpu_policy WHERE gpu_index >= 0", |r| Ok((r.get::<_, i64>(0)? as u32, r.get::<_, i64>(1)? != 0)))?;
    let by_uuid = query(con, "SELECT gpu_uuid, denied FROM gpu_policy_uuid", |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? != 0)))?;
    Ok(resolve(&by_index, &by_uuid, &live_uuids()))
}

pub fn set_denied(con: &Connection, index: u32, denied: bool) -> Result<(), String> {
    // Writes the index row (read by older goethe) and, when NVML names the GPU, its UUID row.
    let flag = if denied { 1i64 } else { 0i64 };
    con.execute(
        "INSERT OR REPLACE INTO gpu_policy (gpu_index, denied, updated_at) VALUES (?1, ?2, CURRENT_TIMESTAMP)",
        rusqlite::params![index as i64, flag],
    )
    .map_err(|e| e.to_string())?;
    if let Some((_, uuid)) = live_uuids().into_iter().find(|(i, _)| *i == index) {
        con.execute(
            "INSERT OR REPLACE INTO gpu_policy_uuid (gpu_uuid, denied, updated_at) VALUES (?1, ?2, CURRENT_TIMESTAMP)",
            rusqlite::params![uuid, flag],
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuListRow {
    pub index: u32,
    pub name: String,
    pub compute_capability: String,
    pub vram_total_mb: u64,
    pub managed_mb: u64,
    pub foreign_mb: u64,
    pub status: String,
    pub(crate) processes: Vec<GpuProcess>,
    pub memory_util_percent: Option<u32>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct GpuProcess {
    pub pid: u32,
    pub goethe: bool,
}

pub fn list_rows(con: &Connection, home: &Path) -> Result<Vec<GpuListRow>, String> {
    let state = hw::load_hardware_state(home)?;
    let managed = placement::managed_pids(con);
    let denied = denied_set(con)?;
    let usage = hw::gpu_usage(&managed)?;
    let mut out = Vec::new();
    for gpu in &state.gpus {
        let live = usage.iter().find(|u| u.index == gpu.index).ok_or(format!("gpu{} is gone; run `goethe doctor --hardware`", gpu.index))?;
        let managed_mb = live.managed_mb;
        let foreign_mb = live.used_mb.saturating_sub(managed_mb);
        let is_denied = denied.contains(&gpu.index);
        out.push(GpuListRow {
            index: gpu.index,
            name: gpu.name.clone(),
            compute_capability: gpu.compute_capability.clone(),
            vram_total_mb: gpu.vram_total_mb,
            managed_mb,
            foreign_mb,
            status: if !crate::gpu_arch::is_supported(&gpu.compute_capability) {
                "UNSUPPORTED".to_string()
            } else if is_denied {
                "DENIED".to_string()
            } else {
                "ALLOWED".to_string()
            },
            processes: live.processes.iter().map(|&(pid, goethe)| GpuProcess { pid, goethe }).collect(),
            memory_util_percent: live.memory_util,
        });
    }
    out.sort_by_key(|r| r.index);
    Ok(out)
}

pub fn validate_gpu_index(home: &Path, index: u32) -> Result<(), String> {
    let indices = hw::profile_gpu_indices(home)?;
    if indices.contains(&index) {
        Ok(())
    } else {
        Err(format!("gpu{index} is not in the hardware profile; run `goethe doctor --hardware`"))
    }
}

pub fn instances_on_gpu(con: &Connection, index: u32) -> Result<Vec<String>, String> {
    let needle = index.to_string();
    let mut stmt = con
        .prepare("SELECT instance_id, gpu_indices FROM loaded_instances WHERE status IN ('STARTING', 'RUNNING', 'RESTARTING', 'DRAINING')")
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows.filter_map(|r| r.ok()) {
        if row
            .1
            .split(',')
            .any(|s| s.trim() == needle)
        {
            out.push(row.0);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(v: &[u32]) -> HashSet<u32> {
        v.iter().copied().collect()
    }

    #[test]
    fn a_uuid_deny_follows_its_gpu_and_overrides_a_stale_index_row() {
        let live = [(0, "B".to_string()), (1, "A".to_string())];
        let uuid = [("A".to_string(), true), ("B".to_string(), false)];
        assert_eq!(resolve(&[(0, true), (1, false)], &uuid, &live), set(&[1]));
    }

    #[test]
    fn index_rows_apply_without_nvml_or_a_uuid_row() {
        assert_eq!(resolve(&[(0, true), (2, true)], &[("A".to_string(), true)], &[]), set(&[0, 2]));
        assert_eq!(resolve(&[(3, true)], &[], &[(3, "C".to_string())]), set(&[3]));
        assert_eq!(resolve(&[], &[("gone".to_string(), true)], &[(0, "A".to_string())]), set(&[]));
    }
}

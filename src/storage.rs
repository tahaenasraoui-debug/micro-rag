use crate::cache::{CacheScope, PersistedCacheEntry, SemanticCache, UsageMetadata};
use crate::index::{DocumentRecord, VectorIndex};
use crate::math::{Metric, VectorError};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

const WAL_MAGIC: &[u8; 8] = b"MRAGWAL2";
const WAL_HEADER_LEN: u64 = 16;
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const WAL_VERSION: u16 = 2;

static COMPACT_SEQ: AtomicU64 = AtomicU64::new(0);

const fn build_crc32_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1;
    while t < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
}

static CRC32_TABLES: [[u32; 256]; 8] = build_crc32_tables();

/// Slicing-by-8 IEEE 802.3 CRC32 checksum over raw bytes.
#[inline]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][(lo >> 24) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(hi >> 24) as usize];
    }
    for &b in rem {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLES[0][idx];
    }
    !crc
}

#[derive(Error, Debug)]
pub enum StorageError {
    #[error("I/O error during persistence: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAL is locked by another writer at {path:?}")]
    Locked { path: PathBuf },
    #[error("Invalid WAL header: {0}")]
    InvalidHeader(String),
    #[error("WAL header mismatch: expected dim={expected_dim} metric={expected_metric:?}, found dim={actual_dim} metric={actual_metric:?}")]
    HeaderMismatch {
        expected_dim: usize,
        expected_metric: Metric,
        actual_dim: usize,
        actual_metric: Metric,
    },
    #[error("Corrupt WAL frame at byte offset {offset}: {reason}")]
    CorruptFrame { offset: u64, reason: String },
    #[error("Checksum mismatch at WAL byte offset {offset}: expected {expected:#010x}, computed {actual:#010x}")]
    ChecksumMismatch {
        offset: u64,
        expected: u32,
        actual: u32,
    },
    #[error("Vector engine error during replay: {0}")]
    Vector(#[from] VectorError),
    #[error("Semantic cache error during replay: {0}")]
    Cache(#[from] crate::cache::CacheError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncPolicy {
    /// Calls `File::sync_data()` on every append.
    #[default]
    Always,
    /// Calls `File::sync_data()` once every `N` appended frames.
    EveryN(usize),
    /// Flushes `BufWriter` to the OS page cache without calling `sync_data()`.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecoveryMode {
    /// Truncates incomplete or corrupt trailing frame at EOF while still failing on mid-log corruption.
    #[default]
    TruncateTornTail,
    /// Fails immediately on any torn tail or checksum mismatch.
    Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WalOptions {
    pub sync_policy: SyncPolicy,
    pub recovery_mode: RecoveryMode,
    pub force_unlock: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReplayReport {
    pub frames_replayed: usize,
    pub truncated_bytes: u64,
    pub corrupt_tail_repaired: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalInspectReport {
    pub version: u16,
    pub dim: usize,
    pub metric: Metric,
    pub file_bytes: u64,
    pub total_frames: usize,
    pub doc_upserts: usize,
    pub doc_deletes: usize,
    pub cache_puts: usize,
    pub cache_invalidations: usize,
    pub has_torn_tail: bool,
    pub first_corrupt_offset: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum WalOperation {
    UpsertDoc(DocumentRecord),
    DeleteDoc(String),
    CachePut(PersistedCacheEntry),
    CacheDelete(u64),
    CacheInvalidateTag(String),
    CacheInvalidateScope(CacheScope),
    CacheClear,
}

struct BinEncoder<'a> {
    buf: &'a mut Vec<u8>,
}

impl<'a> BinEncoder<'a> {
    fn new(buf: &'a mut Vec<u8>) -> Self {
        buf.clear();
        Self { buf }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        self.u32(bytes.len() as u32);
        self.buf.extend_from_slice(bytes);
    }

    fn f32_slice(&mut self, slice: &[f32]) {
        self.u32(slice.len() as u32);
        self.buf.reserve(slice.len() * 4);
        for &val in slice {
            self.buf.extend_from_slice(&val.to_le_bytes());
        }
    }

    fn btreemap(&mut self, map: &BTreeMap<String, String>) {
        self.u32(map.len() as u32);
        for (k, v) in map {
            self.str(k);
            self.str(v);
        }
    }

    fn scope(&mut self, scope: &CacheScope) {
        self.str(&scope.namespace);
        self.str(&scope.model);
        self.str(&scope.prompt_hash);
        self.btreemap(&scope.params);
    }

    fn opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u64(x);
            }
            None => self.u8(0),
        }
    }

    fn usage(&mut self, u: UsageMetadata) {
        self.u64(u.input_tokens);
        self.u64(u.output_tokens);
        self.u64(u.latency_ms);
        self.u64(u.cost_micros);
    }

    fn string_vec(&mut self, items: &[String]) {
        self.u32(items.len() as u32);
        for s in items {
            self.str(s);
        }
    }
}

struct BinDecoder<'a> {
    bytes: &'a [u8],
    pos: usize,
    frame_offset: u64,
}

impl<'a> BinDecoder<'a> {
    fn new(bytes: &'a [u8], frame_offset: u64) -> Self {
        Self {
            bytes,
            pos: 0,
            frame_offset,
        }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn err(&self, msg: impl Into<String>) -> StorageError {
        StorageError::CorruptFrame {
            offset: self.frame_offset,
            reason: msg.into(),
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], StorageError> {
        if self.remaining() < n {
            return Err(self.err(format!("unexpected EOF reading {n} bytes")));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, StorageError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, StorageError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64(&mut self) -> Result<u64, StorageError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn str(&mut self) -> Result<String, StorageError> {
        let len = self.u32()? as usize;
        if len > self.remaining() {
            return Err(self.err(format!("string length {len} exceeds frame bounds")));
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| self.err(format!("invalid UTF-8 string: {e}")))
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>, StorageError> {
        let count = self.u32()? as usize;
        let needed = count
            .checked_mul(4)
            .ok_or_else(|| self.err("vector length overflow"))?;
        if needed > self.remaining() {
            return Err(self.err("vector length exceeds frame bounds"));
        }
        let raw = self.take(needed)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    fn btreemap(&mut self) -> Result<BTreeMap<String, String>, StorageError> {
        let count = self.u32()? as usize;
        let mut map = BTreeMap::new();
        for _ in 0..count {
            let k = self.str()?;
            let v = self.str()?;
            map.insert(k, v);
        }
        Ok(map)
    }

    fn scope(&mut self) -> Result<CacheScope, StorageError> {
        Ok(CacheScope {
            namespace: self.str()?,
            model: self.str()?,
            prompt_hash: self.str()?,
            params: self.btreemap()?,
        })
    }

    fn opt_u64(&mut self) -> Result<Option<u64>, StorageError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u64()?)),
            other => Err(self.err(format!("invalid Option tag {other}"))),
        }
    }

    fn usage(&mut self) -> Result<UsageMetadata, StorageError> {
        Ok(UsageMetadata {
            input_tokens: self.u64()?,
            output_tokens: self.u64()?,
            latency_ms: self.u64()?,
            cost_micros: self.u64()?,
        })
    }

    fn string_vec(&mut self) -> Result<Vec<String>, StorageError> {
        let count = self.u32()? as usize;
        if count > self.remaining() {
            return Err(self.err("string list count exceeds frame bounds"));
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.str()?);
        }
        Ok(out)
    }
}

enum WalOperationRef<'a> {
    UpsertDoc(&'a DocumentRecord),
    DeleteDoc(&'a str),
    CachePut(&'a PersistedCacheEntry),
    CacheDelete(u64),
    CacheInvalidateTag(&'a str),
    CacheInvalidateScope(&'a CacheScope),
    CacheClear,
}

impl<'a> From<&'a WalOperation> for WalOperationRef<'a> {
    fn from(op: &'a WalOperation) -> Self {
        match op {
            WalOperation::UpsertDoc(doc) => WalOperationRef::UpsertDoc(doc),
            WalOperation::DeleteDoc(id) => WalOperationRef::DeleteDoc(id),
            WalOperation::CachePut(entry) => WalOperationRef::CachePut(entry),
            WalOperation::CacheDelete(id) => WalOperationRef::CacheDelete(*id),
            WalOperation::CacheInvalidateTag(tag) => WalOperationRef::CacheInvalidateTag(tag),
            WalOperation::CacheInvalidateScope(scope) => {
                WalOperationRef::CacheInvalidateScope(scope)
            }
            WalOperation::CacheClear => WalOperationRef::CacheClear,
        }
    }
}

impl WalOperationRef<'_> {
    fn encode_into(&self, buf: &mut Vec<u8>) {
        let mut enc = BinEncoder::new(buf);
        match self {
            WalOperationRef::UpsertDoc(doc) => {
                enc.u8(1);
                enc.str(&doc.id);
                enc.f32_slice(&doc.vector);
                enc.str(&doc.text);
                enc.btreemap(&doc.metadata);
            }
            WalOperationRef::DeleteDoc(id) => {
                enc.u8(2);
                enc.str(id);
            }
            WalOperationRef::CachePut(entry) => {
                enc.u8(3);
                enc.u64(entry.entry_id);
                enc.scope(&entry.scope);
                enc.str(&entry.query_text);
                enc.f32_slice(&entry.query_embedding);
                enc.str(&entry.completion);
                enc.string_vec(&entry.tags);
                enc.usage(entry.usage);
                enc.u64(entry.created_at_ms);
                enc.opt_u64(entry.expires_at_ms);
                enc.u64(entry.hits);
            }
            WalOperationRef::CacheDelete(id) => {
                enc.u8(4);
                enc.u64(*id);
            }
            WalOperationRef::CacheInvalidateTag(tag) => {
                enc.u8(5);
                enc.str(tag);
            }
            WalOperationRef::CacheInvalidateScope(scope) => {
                enc.u8(6);
                enc.scope(scope);
            }
            WalOperationRef::CacheClear => {
                enc.u8(7);
            }
        }
    }
}

impl WalOperation {
    fn decode(bytes: &[u8], offset: u64) -> Result<Self, StorageError> {
        let mut dec = BinDecoder::new(bytes, offset);
        let tag = dec.u8()?;
        let op = match tag {
            1 => WalOperation::UpsertDoc(DocumentRecord {
                id: dec.str()?,
                vector: dec.f32_vec()?,
                text: dec.str()?,
                metadata: dec.btreemap()?,
            }),
            2 => WalOperation::DeleteDoc(dec.str()?),
            3 => WalOperation::CachePut(PersistedCacheEntry {
                entry_id: dec.u64()?,
                scope: dec.scope()?,
                query_text: dec.str()?,
                query_embedding: dec.f32_vec()?,
                completion: dec.str()?,
                tags: dec.string_vec()?,
                usage: dec.usage()?,
                created_at_ms: dec.u64()?,
                expires_at_ms: dec.opt_u64()?,
                hits: dec.u64()?,
            }),
            4 => WalOperation::CacheDelete(dec.u64()?),
            5 => WalOperation::CacheInvalidateTag(dec.str()?),
            6 => WalOperation::CacheInvalidateScope(dec.scope()?),
            7 => WalOperation::CacheClear,
            other => {
                return Err(StorageError::CorruptFrame {
                    offset,
                    reason: format!("unknown WAL operation tag {other}"),
                })
            }
        };
        if dec.remaining() != 0 {
            return Err(StorageError::CorruptFrame {
                offset,
                reason: format!("{} trailing bytes in frame payload", dec.remaining()),
            });
        }
        Ok(op)
    }
}

fn lock_path_for(wal_path: &Path) -> PathBuf {
    let mut os = wal_path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

fn unique_compact_temp_path(wal_path: &Path) -> PathBuf {
    let seq = COMPACT_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = wal_path.as_os_str().to_os_string();
    os.push(format!(".compact.{}.{}.tmp", std::process::id(), seq));
    PathBuf::from(os)
}

struct WalLock {
    path: PathBuf,
}

impl WalLock {
    fn acquire(wal_path: &Path, force_unlock: bool) -> Result<Self, StorageError> {
        let lock_path = lock_path_for(wal_path);
        if force_unlock {
            let _ = std::fs::remove_file(&lock_path);
        }
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(StorageError::Locked { path: lock_path });
            }
            Err(e) => return Err(StorageError::Io(e)),
        };
        let _ = writeln!(file, "pid={}", std::process::id());
        let _ = file.flush();
        Ok(Self { path: lock_path })
    }
}

impl Drop for WalLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn encode_header(dim: usize, metric: Metric) -> [u8; 16] {
    let mut hdr = [0u8; 16];
    hdr[..8].copy_from_slice(WAL_MAGIC);
    hdr[8..12].copy_from_slice(&(dim as u32).to_le_bytes());
    hdr[12] = metric.to_byte();
    hdr
}

fn decode_header(hdr: &[u8; 16]) -> Result<(usize, Metric), StorageError> {
    if &hdr[..8] != WAL_MAGIC {
        return Err(StorageError::InvalidHeader(
            "missing MRAGWAL2 magic header".into(),
        ));
    }
    let dim = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let metric = Metric::from_byte(hdr[12])
        .ok_or_else(|| StorageError::InvalidHeader(format!("unknown metric byte {}", hdr[12])))?;
    if dim == 0 {
        return Err(StorageError::InvalidHeader(
            "WAL header reports zero dimension".into(),
        ));
    }
    Ok((dim, metric))
}

fn write_frame_with_buf<W: Write>(
    writer: &mut W,
    op: WalOperationRef<'_>,
    payload: &mut Vec<u8>,
) -> Result<(), StorageError> {
    op.encode_into(payload);
    if payload.len() > MAX_FRAME_BYTES {
        return Err(StorageError::CorruptFrame {
            offset: 0,
            reason: format!("frame payload {} exceeds MAX_FRAME_BYTES", payload.len()),
        });
    }
    let crc = crc32_ieee(payload);
    let len_bytes = (payload.len() as u32).to_le_bytes();
    let crc_bytes = crc.to_le_bytes();
    let hdr = [
        len_bytes[0],
        len_bytes[1],
        len_bytes[2],
        len_bytes[3],
        crc_bytes[0],
        crc_bytes[1],
        crc_bytes[2],
        crc_bytes[3],
    ];
    writer.write_all(&hdr)?;
    writer.write_all(payload)?;
    Ok(())
}

/// Crash-safe Binary WAL v2 (`MRAGWAL2`) with slicing-by-8 CRC32 over raw on-disk payload
/// bytes, advisory `.lock`, torn-tail recovery, configurable `SyncPolicy`, and Windows-safe
/// atomic compaction.
pub struct WalStorage {
    path: PathBuf,
    dim: usize,
    metric: Metric,
    options: WalOptions,
    writer: Option<BufWriter<File>>,
    encode_buf: Vec<u8>,
    pending_unsynced: usize,
    _lock: WalLock,
}

impl WalStorage {
    /// Opens or initializes a Binary WAL v2 file with default options.
    pub fn open<P: AsRef<Path>>(path: P, dim: usize, metric: Metric) -> Result<Self, StorageError> {
        Self::open_with_options(path, dim, metric, WalOptions::default())
    }

    pub fn open_with_options<P: AsRef<Path>>(
        path: P,
        dim: usize,
        metric: Metric,
        options: WalOptions,
    ) -> Result<Self, StorageError> {
        if dim == 0 {
            return Err(VectorError::EmptyVector.into());
        }
        let path_buf = path.as_ref().to_path_buf();
        if let Some(parent) = path_buf.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let lock = WalLock::acquire(&path_buf, options.force_unlock)?;

        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path_buf)?;
        let len = file.metadata()?.len();

        if len == 0 {
            let hdr = encode_header(dim, metric);
            file.write_all(&hdr)?;
            file.flush()?;
            if matches!(options.sync_policy, SyncPolicy::Always) {
                file.sync_data()?;
            }
        } else if len < WAL_HEADER_LEN {
            let mut prefix = vec![0u8; len as usize];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut prefix)?;
            let magic_check = len.min(8) as usize;
            let matches_magic = prefix[..magic_check] == WAL_MAGIC[..magic_check];
            if matches_magic && options.recovery_mode == RecoveryMode::TruncateTornTail {
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&encode_header(dim, metric))?;
                file.flush()?;
                file.sync_data()?;
            } else {
                return Err(StorageError::InvalidHeader(format!(
                    "truncated header ({len} bytes)"
                )));
            }
        } else {
            let mut hdr = [0u8; 16];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut hdr)?;
            let (actual_dim, actual_metric) = decode_header(&hdr)?;
            if actual_dim != dim || actual_metric != metric {
                return Err(StorageError::HeaderMismatch {
                    expected_dim: dim,
                    expected_metric: metric,
                    actual_dim,
                    actual_metric,
                });
            }
        }
        drop(file);

        let writer = Self::open_append_writer(&path_buf)?;
        Ok(Self {
            path: path_buf,
            dim,
            metric,
            options,
            writer: Some(writer),
            encode_buf: Vec::with_capacity(256),
            pending_unsynced: 0,
            _lock: lock,
        })
    }

    fn open_append_writer(path: &Path) -> Result<BufWriter<File>, StorageError> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        Ok(BufWriter::new(file))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn append_ref(&mut self, op: WalOperationRef<'_>) -> Result<(), StorageError> {
        if self.writer.is_none() {
            self.writer = Some(Self::open_append_writer(&self.path)?);
        }
        let writer = self.writer.as_mut().expect("writer initialized");
        write_frame_with_buf(writer, op, &mut self.encode_buf)?;
        writer.flush()?;
        self.pending_unsynced += 1;

        match self.options.sync_policy {
            SyncPolicy::Always => {
                writer.get_ref().sync_data()?;
                self.pending_unsynced = 0;
            }
            SyncPolicy::EveryN(n) if n > 0 && self.pending_unsynced >= n => {
                writer.get_ref().sync_data()?;
                self.pending_unsynced = 0;
            }
            SyncPolicy::EveryN(_) | SyncPolicy::None => {}
        }
        Ok(())
    }

    pub fn append(&mut self, op: &WalOperation) -> Result<(), StorageError> {
        self.append_ref(op.into())
    }

    pub fn append_upsert(&mut self, record: &DocumentRecord) -> Result<(), StorageError> {
        self.append_ref(WalOperationRef::UpsertDoc(record))
    }

    pub fn append_delete_doc(&mut self, id: &str) -> Result<(), StorageError> {
        self.append_ref(WalOperationRef::DeleteDoc(id))
    }

    pub fn append_cache_put(&mut self, entry: &PersistedCacheEntry) -> Result<(), StorageError> {
        self.append_ref(WalOperationRef::CachePut(entry))
    }

    pub fn sync(&mut self) -> Result<(), StorageError> {
        if let Some(ref mut writer) = self.writer {
            writer.flush()?;
            writer.get_ref().sync_data()?;
            self.pending_unsynced = 0;
        }
        Ok(())
    }

    /// Replays all frames into optional `VectorIndex` and/or `SemanticCache`.
    /// Under `RecoveryMode::TruncateTornTail`, incomplete or corrupt trailing bytes at EOF
    /// are truncated cleanly; mid-log corruption always returns an error.
    pub fn replay(
        &mut self,
        mut index: Option<&mut VectorIndex>,
        mut cache: Option<&mut SemanticCache>,
    ) -> Result<ReplayReport, StorageError> {
        if let Some(ref mut writer) = self.writer {
            writer.flush()?;
        }

        let mut file = File::open(&self.path)?;
        let file_len = file.metadata()?.len();
        if file_len < WAL_HEADER_LEN {
            return Err(StorageError::InvalidHeader(format!(
                "WAL shorter than header ({file_len} bytes)"
            )));
        }

        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr)?;
        let (actual_dim, actual_metric) = decode_header(&hdr)?;
        if actual_dim != self.dim || actual_metric != self.metric {
            return Err(StorageError::HeaderMismatch {
                expected_dim: self.dim,
                expected_metric: self.metric,
                actual_dim,
                actual_metric,
            });
        }

        let mut reader = BufReader::new(file);
        let mut offset = WAL_HEADER_LEN;
        let mut report = ReplayReport::default();
        let mut payload = Vec::new();

        while offset < file_len {
            let remaining = file_len - offset;
            if remaining < 8 {
                if self.options.recovery_mode == RecoveryMode::TruncateTornTail {
                    drop(reader);
                    self.truncate_tail(offset)?;
                    report.truncated_bytes = remaining;
                    report.corrupt_tail_repaired = true;
                    break;
                }
                return Err(StorageError::CorruptFrame {
                    offset,
                    reason: "truncated frame header at EOF".into(),
                });
            }

            let mut frame_hdr = [0u8; 8];
            reader.read_exact(&mut frame_hdr)?;
            let payload_len =
                u32::from_le_bytes([frame_hdr[0], frame_hdr[1], frame_hdr[2], frame_hdr[3]])
                    as usize;
            let expected_crc =
                u32::from_le_bytes([frame_hdr[4], frame_hdr[5], frame_hdr[6], frame_hdr[7]]);

            let after_hdr = file_len - (offset + 8);
            if payload_len == 0 || payload_len > MAX_FRAME_BYTES {
                return Err(StorageError::CorruptFrame {
                    offset,
                    reason: format!("invalid payload_len {payload_len}"),
                });
            }
            if after_hdr < payload_len as u64 {
                if self.options.recovery_mode == RecoveryMode::TruncateTornTail {
                    drop(reader);
                    self.truncate_tail(offset)?;
                    report.truncated_bytes = file_len - offset;
                    report.corrupt_tail_repaired = true;
                    break;
                }
                return Err(StorageError::CorruptFrame {
                    offset,
                    reason: "truncated frame payload at EOF".into(),
                });
            }

            payload.resize(payload_len, 0);
            reader.read_exact(&mut payload)?;
            let next_offset = offset + 8 + payload_len as u64;
            let is_eof = next_offset == file_len;

            let actual_crc = crc32_ieee(&payload);
            if actual_crc != expected_crc {
                if is_eof && self.options.recovery_mode == RecoveryMode::TruncateTornTail {
                    drop(reader);
                    self.truncate_tail(offset)?;
                    report.truncated_bytes = file_len - offset;
                    report.corrupt_tail_repaired = true;
                    break;
                }
                return Err(StorageError::ChecksumMismatch {
                    offset,
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }

            let op = match WalOperation::decode(&payload, offset) {
                Ok(op) => op,
                Err(err) => {
                    if is_eof && self.options.recovery_mode == RecoveryMode::TruncateTornTail {
                        drop(reader);
                        self.truncate_tail(offset)?;
                        report.truncated_bytes = file_len - offset;
                        report.corrupt_tail_repaired = true;
                        break;
                    }
                    return Err(err);
                }
            };

            match op {
                WalOperation::UpsertDoc(doc) => {
                    if let Some(ref mut idx) = index {
                        idx.upsert(doc)?;
                    }
                }
                WalOperation::DeleteDoc(id) => {
                    if let Some(ref mut idx) = index {
                        idx.delete(&id);
                    }
                }
                WalOperation::CachePut(entry) => {
                    if let Some(ref mut c) = cache {
                        c.restore_entry(entry)?;
                    }
                }
                WalOperation::CacheDelete(id) => {
                    if let Some(ref mut c) = cache {
                        c.remove(id);
                    }
                }
                WalOperation::CacheInvalidateTag(tag) => {
                    if let Some(ref mut c) = cache {
                        c.invalidate_tag(&tag);
                    }
                }
                WalOperation::CacheInvalidateScope(scope) => {
                    if let Some(ref mut c) = cache {
                        c.invalidate_scope(&scope);
                    }
                }
                WalOperation::CacheClear => {
                    if let Some(ref mut c) = cache {
                        c.clear();
                    }
                }
            }

            offset = next_offset;
            report.frames_replayed += 1;
        }

        Ok(report)
    }

    pub fn replay_into(&mut self, index: &mut VectorIndex) -> Result<ReplayReport, StorageError> {
        self.replay(Some(index), None)
    }

    fn truncate_tail(&mut self, new_len: u64) -> Result<(), StorageError> {
        // Drop active append handle before truncating/reopening for cross-OS safety.
        drop(self.writer.take());
        let f = OpenOptions::new().write(true).open(&self.path)?;
        f.set_len(new_len)?;
        f.sync_all()?;
        drop(f);
        self.writer = Some(Self::open_append_writer(&self.path)?);
        self.pending_unsynced = 0;
        Ok(())
    }

    /// Atomically rewrites the WAL to contain only current live index docs and live cache entries.
    /// Drops the active file handle before renaming so compaction succeeds on Windows as well as Unix.
    pub fn compact(
        &mut self,
        index: Option<&VectorIndex>,
        cache: Option<&SemanticCache>,
    ) -> Result<(), StorageError> {
        let tmp_path = unique_compact_temp_path(&self.path);
        let write_result: Result<(), StorageError> = (|| {
            let tmp_file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            let mut tmp_writer = BufWriter::new(tmp_file);
            tmp_writer.write_all(&encode_header(self.dim, self.metric))?;

            if let Some(idx) = index {
                for doc in idx.documents() {
                    write_frame_with_buf(
                        &mut tmp_writer,
                        WalOperationRef::UpsertDoc(doc),
                        &mut self.encode_buf,
                    )?;
                }
            }
            if let Some(c) = cache {
                // Export oldest -> newest so replaying in order preserves MRU ordering!
                let mut entries = c.export_live_entries();
                entries.reverse();
                for entry in &entries {
                    write_frame_with_buf(
                        &mut tmp_writer,
                        WalOperationRef::CachePut(entry),
                        &mut self.encode_buf,
                    )?;
                }
            }

            tmp_writer.flush()?;
            tmp_writer.get_ref().sync_all()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Some(mut writer) = self.writer.take() {
            let _ = writer.flush();
            drop(writer);
        }

        if let Err(err) = std::fs::rename(&tmp_path, &self.path) {
            let _ = std::fs::remove_file(&tmp_path);
            self.writer = Self::open_append_writer(&self.path).ok();
            return Err(err.into());
        }

        #[cfg(unix)]
        {
            let parent = self
                .path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }

        self.writer = Some(Self::open_append_writer(&self.path)?);
        self.pending_unsynced = 0;
        Ok(())
    }

    /// Read-only inspection of a Binary WAL v2 file without acquiring a writer lock or modifying disk.
    pub fn inspect(path: &Path) -> Result<WalInspectReport, StorageError> {
        let file = File::open(path)?;
        let file_bytes = file.metadata()?.len();
        if file_bytes < WAL_HEADER_LEN {
            return Err(StorageError::InvalidHeader(format!(
                "file too small ({file_bytes} bytes)"
            )));
        }
        let mut reader = BufReader::new(file);
        let mut hdr = [0u8; 16];
        reader.read_exact(&mut hdr)?;
        let (dim, metric) = decode_header(&hdr)?;

        let mut offset = WAL_HEADER_LEN;
        let mut total_frames = 0;
        let mut doc_upserts = 0;
        let mut doc_deletes = 0;
        let mut cache_puts = 0;
        let mut cache_invalidations = 0;
        let mut has_torn_tail = false;
        let mut first_corrupt_offset = None;
        let mut payload = Vec::new();

        while offset < file_bytes {
            let remaining = file_bytes - offset;
            if remaining < 8 {
                has_torn_tail = true;
                first_corrupt_offset = Some(offset);
                break;
            }
            let mut frame_hdr = [0u8; 8];
            reader.read_exact(&mut frame_hdr)?;
            let payload_len =
                u32::from_le_bytes([frame_hdr[0], frame_hdr[1], frame_hdr[2], frame_hdr[3]])
                    as usize;
            let expected_crc =
                u32::from_le_bytes([frame_hdr[4], frame_hdr[5], frame_hdr[6], frame_hdr[7]]);

            let after_hdr = file_bytes - (offset + 8);
            if payload_len == 0 || payload_len > MAX_FRAME_BYTES {
                first_corrupt_offset = Some(offset);
                break;
            }
            if after_hdr < payload_len as u64 {
                has_torn_tail = true;
                first_corrupt_offset = Some(offset);
                break;
            }

            payload.resize(payload_len, 0);
            reader.read_exact(&mut payload)?;
            let next_offset = offset + 8 + payload_len as u64;
            let is_eof = next_offset == file_bytes;

            if crc32_ieee(&payload) != expected_crc {
                if is_eof {
                    has_torn_tail = true;
                }
                first_corrupt_offset = Some(offset);
                break;
            }

            match WalOperation::decode(&payload, offset) {
                Ok(op) => {
                    total_frames += 1;
                    match op {
                        WalOperation::UpsertDoc(_) => doc_upserts += 1,
                        WalOperation::DeleteDoc(_) => doc_deletes += 1,
                        WalOperation::CachePut(_) => cache_puts += 1,
                        WalOperation::CacheDelete(_)
                        | WalOperation::CacheInvalidateTag(_)
                        | WalOperation::CacheInvalidateScope(_)
                        | WalOperation::CacheClear => cache_invalidations += 1,
                    }
                }
                Err(_) => {
                    if is_eof {
                        has_torn_tail = true;
                    }
                    first_corrupt_offset = Some(offset);
                    break;
                }
            }
            offset = next_offset;
        }

        Ok(WalInspectReport {
            version: WAL_VERSION,
            dim,
            metric,
            file_bytes,
            total_frames,
            doc_upserts,
            doc_deletes,
            cache_puts,
            cache_invalidations,
            has_torn_tail,
            first_corrupt_offset,
        })
    }
}

impl Drop for WalStorage {
    fn drop(&mut self) {
        if let Some(mut writer) = self.writer.take() {
            let _ = writer.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{CacheConfig, CacheInsert};
    use crate::index::IndexType;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_wal_path(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut p = std::env::temp_dir();
        p.push(format!(
            "micro_rag_v2_{}_{}_{}.wal",
            label,
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(lock_path_for(&p));
        p
    }

    fn cleanup_wal(path: &Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(lock_path_for(path));
    }

    #[test]
    fn test_crc32_ieee_known_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn test_binary_wal_append_replay_compact_docs_and_cache() {
        let path = temp_wal_path("docs_cache_compact");
        {
            let mut wal = WalStorage::open(&path, 3, Metric::Cosine).unwrap();
            wal.append_upsert(&DocumentRecord {
                id: "k1".into(),
                vector: vec![1.0, 0.0, 0.0],
                text: "Initial v1".into(),
                metadata: BTreeMap::from([("env".into(), "prod".into())]),
            })
            .unwrap();
            wal.append_upsert(&DocumentRecord {
                id: "k1".into(),
                vector: vec![0.0, 1.0, 0.0],
                text: "Updated v2".into(),
                metadata: BTreeMap::from([("env".into(), "prod".into())]),
            })
            .unwrap();
            wal.append_upsert(&DocumentRecord {
                id: "k2".into(),
                vector: vec![0.0, 0.0, 1.0],
                text: "To be deleted".into(),
                metadata: BTreeMap::new(),
            })
            .unwrap();
            wal.append_delete_doc("k2").unwrap();

            let mut cache = SemanticCache::new(CacheConfig::new(4, 3, 0.9)).unwrap();
            cache
                .insert(CacheInsert::new(
                    CacheScope::new("ns1"),
                    "How do I update?",
                    vec![0.0, 1.0, 0.0],
                    "Answer v2",
                ))
                .unwrap();
            for entry in cache.export_live_entries() {
                wal.append_cache_put(&entry).unwrap();
            }
        }

        let mut idx = VectorIndex::new(3, Metric::Cosine, IndexType::Flat).unwrap();
        let mut cache = SemanticCache::new(CacheConfig::new(4, 3, 0.9)).unwrap();
        {
            let mut wal = WalStorage::open(&path, 3, Metric::Cosine).unwrap();
            let rep = wal.replay(Some(&mut idx), Some(&mut cache)).unwrap();
            assert_eq!(rep.frames_replayed, 5);
            assert_eq!(idx.len(), 1);
            assert_eq!(idx.get("k1").unwrap().text, "Updated v2");
            assert_eq!(cache.len(), 1);

            wal.compact(Some(&idx), Some(&cache)).unwrap();
        }

        let report = WalStorage::inspect(&path).unwrap();
        assert_eq!(report.total_frames, 2);
        assert_eq!(report.doc_upserts, 1);
        assert_eq!(report.cache_puts, 1);
        assert!(!report.has_torn_tail);
        cleanup_wal(&path);
    }

    #[test]
    fn test_torn_tail_truncates_cleanly_while_mid_log_corruption_fails() {
        let path = temp_wal_path("torn_vs_mid");
        {
            let mut wal = WalStorage::open(&path, 3, Metric::Cosine).unwrap();
            wal.append_upsert(&DocumentRecord {
                id: "good-1".into(),
                vector: vec![1.0, 0.0, 0.0],
                text: "first".into(),
                metadata: BTreeMap::new(),
            })
            .unwrap();
            wal.append_upsert(&DocumentRecord {
                id: "good-2".into(),
                vector: vec![0.0, 1.0, 0.0],
                text: "second".into(),
                metadata: BTreeMap::new(),
            })
            .unwrap();
        }

        // Append torn trailing bytes -> TruncateTornTail repairs cleanly
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[100, 0, 0, 0, 0xAA, 0xBB, 0xCC, 0xDD, 1, 2, 3])
                .unwrap();
        }

        let inspect_before = WalStorage::inspect(&path).unwrap();
        assert!(inspect_before.has_torn_tail);

        {
            let mut idx = VectorIndex::new(3, Metric::Cosine, IndexType::Flat).unwrap();
            let mut wal = WalStorage::open(&path, 3, Metric::Cosine).unwrap();
            let rep = wal.replay_into(&mut idx).unwrap();
            assert_eq!(rep.frames_replayed, 2);
            assert!(rep.corrupt_tail_repaired);
            assert_eq!(rep.truncated_bytes, 11);
            assert_eq!(idx.len(), 2);
        }

        // Flip a byte inside frame 1 (mid-log corruption) -> MUST error
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[25] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        let mut idx = VectorIndex::new(3, Metric::Cosine, IndexType::Flat).unwrap();
        let mut wal = WalStorage::open(&path, 3, Metric::Cosine).unwrap();
        let err = wal.replay_into(&mut idx).unwrap_err();
        assert!(matches!(err, StorageError::ChecksumMismatch { .. }));
        drop(wal);
        cleanup_wal(&path);
    }

    #[test]
    fn test_advisory_lock_and_header_mismatch() {
        let path = temp_wal_path("lock_header");
        let wal = WalStorage::open(&path, 4, Metric::Cosine).unwrap();
        assert!(matches!(
            WalStorage::open(&path, 4, Metric::Cosine).err(),
            Some(StorageError::Locked { .. })
        ));
        drop(wal);

        assert!(matches!(
            WalStorage::open(&path, 8, Metric::Cosine).err(),
            Some(StorageError::HeaderMismatch { .. })
        ));
        cleanup_wal(&path);
    }

    fn crc32_ieee_reference(bytes: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn test_crc32_ieee_slicing_by_8_matches_reference_across_lengths_and_alignments() {
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let mut data = Vec::with_capacity(4096 + 8);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..(4096 + 8) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            data.push((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8);
        }

        for align in 0..8 {
            for len in 0..=65 {
                let slice = &data[align..align + len];
                assert_eq!(
                    crc32_ieee(slice),
                    crc32_ieee_reference(slice),
                    "mismatch at align={align}, len={len}"
                );
            }
        }

        for len in [127usize, 128, 129, 1024, 4096] {
            let slice = &data[..len];
            assert_eq!(crc32_ieee(slice), crc32_ieee_reference(slice));
        }
    }

    #[test]
    fn test_wal_append_reuses_encode_buffer_across_frames() {
        let path = temp_wal_path("reuse_encode_buf");
        {
            let mut wal = WalStorage::open(&path, 64, Metric::Cosine).unwrap();
            let doc1 = DocumentRecord {
                id: "doc-1".into(),
                vector: vec![0.125; 64],
                text: "first document payload".into(),
                metadata: BTreeMap::from([("env".into(), "prod".into())]),
            };
            wal.append_upsert(&doc1).unwrap();
            let ptr1 = wal.encode_buf.as_ptr();
            let cap1 = wal.encode_buf.capacity();
            assert!(cap1 >= 256);

            let doc2 = DocumentRecord {
                id: "doc-2".into(),
                vector: vec![0.25; 64],
                text: "second doc".into(),
                metadata: BTreeMap::new(),
            };
            wal.append_upsert(&doc2).unwrap();
            assert_eq!(wal.encode_buf.as_ptr(), ptr1);
            assert_eq!(wal.encode_buf.capacity(), cap1);

            wal.append_delete_doc("doc-1").unwrap();
            assert_eq!(wal.encode_buf.as_ptr(), ptr1);
            assert_eq!(wal.encode_buf.capacity(), cap1);
        }

        let mut idx = VectorIndex::new(64, Metric::Cosine, IndexType::Flat).unwrap();
        let mut wal = WalStorage::open(&path, 64, Metric::Cosine).unwrap();
        let rep = wal.replay_into(&mut idx).unwrap();
        assert_eq!(rep.frames_replayed, 3);
        assert_eq!(idx.len(), 1);
        assert!(idx.get("doc-1").is_none());
        assert_eq!(idx.get("doc-2").unwrap().text, "second doc");
        drop(wal);
        cleanup_wal(&path);
    }
}

use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::time::{Duration, Instant};

use core_foundation::{
  array::CFArray,
  base::{CFType, TCFType},
  dictionary::CFDictionary,
  number::CFNumber,
  string::CFString,
};
use macmon::sources::{IOServiceIterator, cfio_get_props};

pub const SAMPLE_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProcessId {
  pub pid: libc::pid_t,
  pub(super) birth: u64,
}

#[derive(Debug, Default)]
pub struct Process {
  pub id: ProcessId,
  pub name: String,
  pub stats: ProcessStats,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessStats {
  pub cpu_time: Option<u64>,
  pub cpu_percent: Option<f64>,
  pub gpu_percent: Option<f64>,
  pub threads: Option<u32>,
  pub memory: Option<u64>,
}

impl ProcessStats {
  pub fn add(&mut self, other: Self) {
    fn sum<T>(a: Option<T>, b: Option<T>, add: impl FnOnce(T, T) -> T) -> Option<T> {
      match (a, b) {
        (Some(a), Some(b)) => Some(add(a, b)),
        (a, b) => a.or(b),
      }
    }

    self.cpu_time = sum(self.cpu_time, other.cpu_time, u64::saturating_add);
    self.cpu_percent = sum(self.cpu_percent, other.cpu_percent, |a, b| a + b);
    self.gpu_percent = sum(self.gpu_percent, other.gpu_percent, |a, b| a + b);
    self.threads = sum(self.threads, other.threads, u32::saturating_add);
    self.memory = sum(self.memory, other.memory, u64::saturating_add);
  }
}

#[derive(Default)]
pub struct ProcessSampler {
  previous: Option<Baseline>,
}

struct Baseline {
  at: Instant,
  cpu: HashMap<ProcessId, Option<u64>>,
  gpu: Option<GpuClients>,
}

#[repr(C)]
struct MachTimebase {
  numer: u32,
  denom: u32,
}

unsafe extern "C" {
  fn mach_timebase_info(info: *mut MachTimebase) -> i32;
}

impl ProcessSampler {
  pub fn sample(&mut self) -> Option<Vec<Process>> {
    if self.previous.as_ref().is_none_or(|sample| sample.at.elapsed() >= 2 * SAMPLE_INTERVAL) {
      self.collect()?;
      std::thread::sleep(Duration::from_millis(250));
    }
    self.collect()
  }

  fn collect(&mut self) -> Option<Vec<Process>> {
    let at = Instant::now();
    let mut timebase = MachTimebase { numer: 0, denom: 0 };
    let timebase = (unsafe { mach_timebase_info(&mut timebase) } == 0).then_some(timebase);
    let mut processes: Vec<_> =
      process_ids()?.into_iter().filter_map(|pid| read_process(pid, timebase.as_ref())).collect();
    let gpu = gpu_clients();

    if let Some(previous) = &self.previous {
      let elapsed = at.duration_since(previous.at);
      let gpu_usage =
        gpu.as_ref().zip(previous.gpu.as_ref()).map(|(now, old)| gpu_deltas(now, old));
      for process in &mut processes {
        if let Some(old_cpu) = previous.cpu.get(&process.id) {
          process.stats.cpu_percent = process
            .stats
            .cpu_time
            .zip(*old_cpu)
            .and_then(|(now, old)| now.checked_sub(old))
            .map(|delta| usage_percent(delta, elapsed));
          process.stats.gpu_percent = gpu_usage.as_ref().map(|usage| {
            usage_percent(usage.get(&process.id.pid).copied().unwrap_or_default(), elapsed)
          });
        }
      }
    }

    self.previous = Some(Baseline {
      at,
      cpu: processes.iter().map(|process| (process.id, process.stats.cpu_time)).collect(),
      gpu,
    });
    Some(processes)
  }
}

fn usage_percent(nanoseconds: u64, elapsed: Duration) -> f64 {
  100.0 * Duration::from_nanos(nanoseconds).div_duration_f64(elapsed)
}

fn process_ids() -> Option<Vec<libc::pid_t>> {
  let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
  if count <= 0 {
    return None;
  }

  let mut pids = vec![0; count as usize + 64];
  loop {
    let bytes = i32::try_from(std::mem::size_of_val(pids.as_slice())).ok()?;
    let count = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), bytes) };
    if count <= 0 {
      return None;
    }
    if (count as usize) < pids.len() {
      pids.truncate(count as usize);
      return Some(pids);
    }
    pids.resize(pids.len() * 2, 0);
  }
}

// T must be the C struct or buffer defined for this proc_pidinfo flavor.
unsafe fn pid_info<T>(pid: libc::pid_t, flavor: i32) -> Option<T> {
  let mut info = MaybeUninit::<T>::uninit();
  let bytes = size_of::<T>() as i32;
  let result = unsafe { libc::proc_pidinfo(pid, flavor, 0, info.as_mut_ptr().cast(), bytes) };
  (result == bytes).then(|| unsafe { info.assume_init() })
}

fn read_process(pid: libc::pid_t, timebase: Option<&MachTimebase>) -> Option<Process> {
  if pid <= 0 {
    return None;
  }
  if let Some(info) = unsafe { pid_info::<libc::proc_taskallinfo>(pid, libc::PROC_PIDTASKALLINFO) }
  {
    let bsd = info.pbsd;
    let task = info.ptinfo;
    let birth = bsd.pbi_start_tvsec * 1_000_000 + bsd.pbi_start_tvusec;
    return Some(Process {
      id: ProcessId { pid, birth },
      name: process_name(if bsd.pbi_name[0] == 0 { &bsd.pbi_comm } else { &bsd.pbi_name }),
      stats: ProcessStats {
        cpu_time: timebase
          .and_then(|info| cpu_time_ns(task.pti_total_user, task.pti_total_system, info)),
        threads: u32::try_from(task.pti_threadnum).ok(),
        memory: Some(task.pti_resident_size),
        ..Default::default()
      },
    });
  }

  // Short BSD info and the unique ID are available for processes owned by other users.
  const PROC_PIDUNIQIDENTIFIERINFO: i32 = 17;
  let info = unsafe { pid_info::<libc::proc_bsdshortinfo>(pid, libc::PROC_PIDT_SHORTBSDINFO) }?;
  let identifiers = unsafe { pid_info::<[u64; 7]>(pid, PROC_PIDUNIQIDENTIFIERINFO) }?;
  Some(Process {
    // The process's unique ID follows the 16-byte executable UUID.
    id: ProcessId { pid, birth: identifiers[2] },
    name: process_name(&info.pbsi_comm),
    ..Process::default()
  })
}

fn cpu_time_ns(user_ticks: u64, system_ticks: u64, timebase: &MachTimebase) -> Option<u64> {
  let ticks = u128::from(user_ticks) + u128::from(system_ticks);
  let ns = (ticks * u128::from(timebase.numer)).checked_div(u128::from(timebase.denom))?;
  ns.try_into().ok()
}

fn process_name(name: &[libc::c_char]) -> String {
  let bytes = unsafe { std::slice::from_raw_parts(name.as_ptr().cast::<u8>(), name.len()) };
  let bytes = CStr::from_bytes_until_nul(bytes).map_or(bytes, CStr::to_bytes);
  String::from_utf8_lossy(bytes).chars().map(|c| if c.is_control() { ' ' } else { c }).collect()
}

// GPU counters belong to registry clients, which can come and go during a process's lifetime.
type GpuClients = HashMap<u64, (libc::pid_t, u64)>;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
  fn IORegistryEntryGetChildIterator(entry: u32, plane: *const libc::c_char, iter: *mut u32)
  -> i32;
  fn IORegistryEntryGetRegistryEntryID(entry: u32, id: *mut u64) -> i32;
  fn IOIteratorNext(iter: u32) -> u32;
  fn IOObjectRelease(object: u32) -> i32;
}

fn gpu_clients() -> Option<GpuClients> {
  let mut clients = GpuClients::new();
  for (accelerator, _) in IOServiceIterator::new("IOAccelerator").ok()? {
    let mut iter = 0;
    let result = unsafe {
      let result = IORegistryEntryGetChildIterator(accelerator, c"IOService".as_ptr(), &mut iter);
      IOObjectRelease(accelerator);
      result
    };
    if result != 0 {
      continue;
    }
    loop {
      let entry = unsafe { IOIteratorNext(iter) };
      if entry == 0 {
        break;
      }
      let mut id = 0;
      if unsafe { IORegistryEntryGetRegistryEntryID(entry, &mut id) } == 0
        && let Some(usage) = gpu_client_usage(entry)
      {
        clients.insert(id, usage);
      }
      unsafe { IOObjectRelease(entry) };
    }
    unsafe { IOObjectRelease(iter) };
  }
  (!clients.is_empty()).then_some(clients)
}

fn gpu_client_usage(entry: u32) -> Option<(libc::pid_t, u64)> {
  let props = cfio_get_props(entry, String::new()).ok()?;
  let props = unsafe { CFDictionary::<CFString, CFType>::wrap_under_create_rule(props) };
  let creator =
    props.find(CFString::from_static_string("IOUserClientCreator"))?.downcast::<CFString>()?;
  let creator = creator.to_string();
  let pid = creator.strip_prefix("pid ")?.split_once(',')?.0.parse().ok()?;
  let usage = props.find(CFString::from_static_string("AppUsage"))?.downcast::<CFArray>()?;
  let counter = CFString::from_static_string("accumulatedGPUTime");
  let nanoseconds = usage
    .iter()
    .filter_map(|item| {
      let item = unsafe { CFType::wrap_under_get_rule(*item) }.downcast_into::<CFDictionary>()?;
      let props = unsafe {
        CFDictionary::<CFString, CFType>::wrap_under_get_rule(item.as_concrete_TypeRef())
      };
      let value = props.find(&counter)?.downcast::<CFNumber>()?.to_i64()?;
      u64::try_from(value).ok()
    })
    .fold(0, u64::saturating_add);
  Some((pid, nanoseconds))
}

fn gpu_deltas(now: &GpuClients, old: &GpuClients) -> HashMap<libc::pid_t, u64> {
  let mut totals = HashMap::<_, u64>::new();
  for (id, &(pid, ns)) in now {
    let previous = old.get(id).map_or(0, |&(_, previous)| previous);
    let total = totals.entry(pid).or_default();
    *total = total.saturating_add(ns.saturating_sub(previous));
  }
  totals
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn converts_mach_ticks_to_cpu_nanoseconds() {
    let timebase = MachTimebase { numer: 125, denom: 3 };
    assert_eq!(cpu_time_ns(20_000_000, 4_000_000, &timebase), Some(1_000_000_000));
  }

  #[test]
  fn combines_gpu_client_deltas_and_ignores_removed_or_reset_counters() {
    let old = GpuClients::from([(10, (123, 100)), (11, (123, 500)), (12, (123, 1_000))]);
    let now = GpuClients::from([(10, (123, 120)), (12, (123, 25)), (13, (123, 10))]);
    assert_eq!(gpu_deltas(&now, &old)[&123], 30);
    assert_eq!(usage_percent(2_500_000_000, SAMPLE_INTERVAL), 50.0);
  }
}

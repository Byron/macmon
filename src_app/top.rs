mod processes;

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, hash_map::Entry};

use ratatui::crossterm::event::{KeyCode, MouseButton, MouseEvent, MouseEventKind};
use ratatui::{layout::Flex, prelude::*, widgets::*};

pub use processes::{Process, ProcessSampler, SAMPLE_INTERVAL};
use processes::{ProcessId, ProcessStats};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Column {
  Name,
  Pid,
  CpuTime,
  #[default]
  Cpu,
  Gpu,
  Threads,
  Memory,
}

const COLUMNS: [(Column, &str, Constraint); 7] = [
  (Column::Name, "Process", Constraint::Min(9)),
  (Column::Pid, "PID", Constraint::Length(6)),
  (Column::CpuTime, "CPU time", Constraint::Length(10)),
  (Column::Cpu, "CPU%", Constraint::Length(7)),
  (Column::Gpu, "GPU%", Constraint::Length(7)),
  (Column::Threads, "Threads", Constraint::Length(9)),
  (Column::Memory, "Memory", Constraint::Length(10)),
];
const SPACING: u16 = 1;

impl Column {
  fn descending(self) -> bool {
    !matches!(self, Self::Name | Self::Pid)
  }

  fn compare(self, a: &ProcessRow, b: &ProcessRow, descending: bool) -> Ordering {
    fn values<T: PartialOrd>(a: Option<T>, b: Option<T>, descending: bool) -> Ordering {
      match (a, b) {
        (Some(a), Some(b)) => {
          let order = a.partial_cmp(&b).unwrap_or(Ordering::Equal);
          if descending { order.reverse() } else { order }
        }
        (a, b) => b.is_some().cmp(&a.is_some()),
      }
    }

    match self {
      Self::Name => values(Some(&a.name), Some(&b.name), descending),
      Self::Pid => values(a.pid(), b.pid(), descending),
      Self::CpuTime => values(a.stats.cpu_time, b.stats.cpu_time, descending),
      Self::Cpu => values(a.stats.cpu_percent, b.stats.cpu_percent, descending),
      Self::Gpu => values(a.stats.gpu_percent, b.stats.gpu_percent, descending),
      Self::Threads => values(a.stats.threads, b.stats.threads, descending),
      Self::Memory => values(a.stats.memory, b.stats.memory, descending),
    }
  }
}

#[derive(Clone, Copy, Debug)]
enum RowKind {
  Process(ProcessId),
  Group(usize),
}

#[derive(Debug)]
enum Selection {
  Process(ProcessId),
  Group(String),
}

#[derive(Debug)]
struct ProcessRow {
  kind: RowKind,
  name: String,
  stats: ProcessStats,
}

impl From<&Process> for ProcessRow {
  fn from(process: &Process) -> Self {
    Self { kind: RowKind::Process(process.id), name: process.name.clone(), stats: process.stats }
  }
}

impl ProcessRow {
  fn pid(&self) -> Option<libc::pid_t> {
    match self.kind {
      RowKind::Process(id) => Some(id.pid),
      RowKind::Group(_) => None,
    }
  }

  fn selection(&self) -> Selection {
    match self.kind {
      RowKind::Process(id) => Selection::Process(id),
      RowKind::Group(_) => Selection::Group(self.name.clone()),
    }
  }

  fn label(&self, width: usize) -> String {
    let RowKind::Group(count) = self.kind else { return self.name.clone() };
    let suffix = format!(" [{count}]");
    let name_width = width.saturating_sub(suffix.len());
    if Line::from(self.name.as_str()).width() <= name_width {
      format!("{}{suffix}", self.name)
    } else if name_width > 0 {
      let end = self
        .name
        .char_indices()
        .map(|(i, _)| i)
        .take_while(|&i| Line::from(&self.name[..i]).width() < name_width)
        .last()
        .unwrap_or(0);
      format!("{}…{suffix}", &self.name[..end])
    } else {
      suffix.trim_start().to_string()
    }
  }
}

#[derive(Debug, Default)]
pub struct Top {
  processes: Vec<Process>,
  rows: Vec<ProcessRow>,
  expanded: HashSet<String>,
  selected: Option<Selection>,
  last_selection: Option<Selection>,
  column: Column,
  reversed: bool,
  offset: usize,
  area: Rect,
}

impl Top {
  pub fn update(&mut self, processes: Vec<Process>) {
    if let Some(Selection::Process(id)) = self.selected
      && let Some(process) = processes.iter().find(|p| p.id == id)
      && processes.iter().any(|p| p.id != id && p.name == process.name)
    {
      self.expanded.insert(process.name.clone());
    }
    self.processes = processes;
    self.rebuild_rows();
    if self.selected.is_some() && self.selected_index().is_none() {
      self.selected = None;
      self.offset = 0;
    }
  }

  fn rebuild_rows(&mut self) {
    self.rows.clear();
    let mut grouped = HashMap::new();
    for process in &self.processes {
      if self.expanded.contains(&process.name) {
        self.rows.push(ProcessRow::from(process));
        continue;
      }
      match grouped.entry(process.name.as_str()) {
        Entry::Vacant(entry) => {
          entry.insert(ProcessRow::from(process));
        }
        Entry::Occupied(mut entry) => {
          let row = entry.get_mut();
          row.stats.add(process.stats);
          row.kind = RowKind::Group(match row.kind {
            RowKind::Process(_) => 2,
            RowKind::Group(count) => count + 1,
          });
        }
      }
    }
    self.rows.extend(grouped.into_values());
    self.sort();
  }

  pub fn selected_pid(&self) -> Option<libc::pid_t> {
    self.selected_index().and_then(|index| self.rows[index].pid())
  }

  fn sort(&mut self) {
    let descending = self.column.descending() ^ self.reversed;
    self.rows.sort_unstable_by(|a, b| {
      self
        .column
        .compare(a, b, descending)
        .then_with(|| a.name.cmp(&b.name))
        .then_with(|| a.pid().cmp(&b.pid()))
    });
  }

  fn sort_by(&mut self, column: Column) {
    self.reversed = self.column == column && !self.reversed;
    self.column = column;
    self.sort();
    if self.selected.is_none() {
      self.offset = 0;
    }
  }

  fn selected_index(&self) -> Option<usize> {
    self.selection_index(self.selected.as_ref()?)
  }

  fn selection_index(&self, selection: &Selection) -> Option<usize> {
    match selection {
      Selection::Process(id) => {
        self.rows.iter().position(|row| matches!(row.kind, RowKind::Process(pid) if pid == *id))
      }
      Selection::Group(name) => self.rows.iter().position(|row| row.name == *name),
    }
  }

  fn toggle_selection(&mut self, index: usize) {
    if self.selected_index() == Some(index) {
      self.last_selection = self.selected.take();
    } else if let Some(row) = self.rows.get(index) {
      self.selected = Some(row.selection());
      self.last_selection = None;
    }
  }

  fn visible_rows(&self) -> usize {
    self.area.height.saturating_sub(1) as usize
  }

  fn columns(&self) -> [Rect; COLUMNS.len()] {
    Layout::horizontal(COLUMNS.map(|(_, _, width)| width))
      .flex(Flex::Start)
      .spacing(SPACING)
      .areas(self.area)
  }

  fn toggle_group(&mut self) {
    let Some(index) = self.selected_index() else { return };
    let row = &self.rows[index];
    let name = row.name.clone();
    if matches!(row.kind, RowKind::Group(_)) {
      self.expanded.insert(name.clone());
      self.rebuild_rows();
      self.selected = self.rows.iter().find(|row| row.name == name).map(ProcessRow::selection);
    } else if self.expanded.remove(&name) {
      self.rebuild_rows();
      self.selected = Some(Selection::Group(name));
    }
  }

  pub fn key(&mut self, key: KeyCode) {
    match key {
      KeyCode::Char(key @ '1'..='7') => self.sort_by(COLUMNS[key as usize - '1' as usize].0),
      KeyCode::Esc => {
        self.selected = None;
        self.last_selection = None;
      }
      KeyCode::Enter => self.toggle_group(),
      KeyCode::Char(' ') if self.visible_rows() > 0 => {
        let index = self.selected_index().or_else(|| {
          let index = self.selection_index(self.last_selection.as_ref()?)?;
          (self.offset..self.offset + self.visible_rows()).contains(&index).then_some(index)
        });
        self.toggle_selection(index.unwrap_or(self.offset));
      }
      KeyCode::Up | KeyCode::Down => {
        let index = self.selected_index().map_or(self.offset, |index| match key {
          KeyCode::Up => index.saturating_sub(1),
          _ => (index + 1).min(self.rows.len().saturating_sub(1)),
        });
        self.selected = self.rows.get(index).map(ProcessRow::selection);
        self.last_selection = None;
      }
      KeyCode::PageUp | KeyCode::PageDown => {
        let page = self.visible_rows();
        if page == 0 {
          return;
        }
        let step = if key == KeyCode::PageUp { -(page as isize) } else { page as isize };
        if let Some(index) = self.selected_index() {
          let next = index.saturating_add_signed(step).min(self.rows.len() - 1);
          if next != index {
            self.selected = Some(self.rows[next].selection());
          }
        }
        self.offset =
          self.offset.saturating_add_signed(step).min(self.rows.len().saturating_sub(page));
      }
      _ => {}
    }
  }

  pub fn mouse(&mut self, event: MouseEvent) {
    let position = Position::new(event.column, event.row);
    if !self.area.contains(position) {
      return;
    }
    match event.kind {
      MouseEventKind::Down(MouseButton::Left) if event.row == self.area.y => {
        if let Some(index) = self.columns().iter().position(|area| area.contains(position)) {
          self.sort_by(COLUMNS[index].0);
        }
      }
      MouseEventKind::Down(MouseButton::Left) => {
        let index = self.offset + usize::from(event.row - self.area.y - 1);
        self.toggle_selection(index);
      }
      MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
        let visible = self.visible_rows();
        self.offset = match event.kind {
          MouseEventKind::ScrollUp => self.offset.saturating_sub(3),
          _ => (self.offset + 3).min(self.rows.len().saturating_sub(visible)),
        };
        if self.selected_index().is_some_and(|i| !(self.offset..self.offset + visible).contains(&i))
        {
          self.selected = None;
        }
      }
      _ => {}
    }
  }

  pub fn render(&mut self, frame: &mut Frame, area: Rect, block: Block) {
    self.area = block.inner(area);
    frame.render_widget(block, area);
    if self.area.is_empty() {
      return;
    }

    let visible = self.visible_rows();
    let selected = self.selected_index();
    self.offset = self.offset.min(self.rows.len().saturating_sub(visible));
    if let Some(index) = selected.filter(|_| visible > 0) {
      self.offset = self.offset.clamp((index + 1).saturating_sub(visible), index);
    }

    let header = COLUMNS.map(|(column, label, _)| {
      if column == self.column {
        let arrow = if column.descending() ^ self.reversed { '↓' } else { '↑' };
        format!("{label} {arrow}")
      } else {
        label.to_string()
      }
    });
    let row_count = visible.min(self.rows.len() - self.offset);
    let name_width = usize::from(self.columns()[0].width);
    let rows =
      self.rows[self.offset..self.offset + row_count].iter().enumerate().map(|(i, process)| {
        let stats = process.stats;
        let mut row = Row::new([
          Cell::from(process.label(name_width)),
          number_cell(process.pid().map_or_else(unavailable, |pid| pid.to_string())),
          number_cell(format_cpu_time(stats.cpu_time)),
          number_cell(format_percent(stats.cpu_percent)),
          number_cell(format_percent(stats.gpu_percent)),
          number_cell(stats.threads.map_or_else(unavailable, |n| n.to_string())),
          number_cell(format_memory(stats.memory)),
        ]);
        if selected == Some(self.offset + i) {
          row = row.style(Modifier::REVERSED);
        }
        row
      });
    let table = Table::new(rows, COLUMNS.map(|(_, _, width)| width))
      .flex(Flex::Start)
      .column_spacing(SPACING)
      .header(Row::new(header).style(Modifier::BOLD));
    frame.render_widget(table, self.area);

    if self.rows.is_empty() && visible > 0 {
      let message = Rect { y: self.area.y + 1, height: 1, ..self.area };
      frame.render_widget(Paragraph::new("Waiting for process data…"), message);
    }
  }
}

fn number_cell(value: String) -> Cell<'static> {
  Cell::from(Line::from(value).right_aligned())
}

fn unavailable() -> String {
  "—".to_string()
}

fn format_cpu_time(time: Option<u64>) -> String {
  let Some(ns) = time else { return unavailable() };
  let seconds = ns / 1_000_000_000;
  let minutes = seconds / 60;
  if minutes >= 60 {
    format!("{}:{:02}:{:02}", minutes / 60, minutes % 60, seconds % 60)
  } else {
    format!("{minutes}:{:02}.{:02}", seconds % 60, ns / 10_000_000 % 100)
  }
}

fn format_percent(percent: Option<f64>) -> String {
  percent.map_or_else(unavailable, |value| format!("{value:.1}"))
}

fn format_memory(memory: Option<u64>) -> String {
  let Some(bytes) = memory else { return unavailable() };
  let kib = bytes as f64 / 1024.0;
  let mib = kib / 1024.0;
  if mib >= 1024.0 {
    format!("{:.1} GiB", mib / 1024.0)
  } else if mib >= 1.0 {
    format!("{mib:.1} MiB")
  } else {
    format!("{kib:.0} KiB")
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use ratatui::backend::TestBackend;
  use ratatui::crossterm::event::KeyModifiers;

  #[test]
  fn paging_scrolls_visible_rows_and_moves_an_existing_selection() {
    let mut top = Top { area: Rect::new(0, 0, 80, 4), ..Default::default() };
    top.update(
      (1..=8)
        .map(|pid| Process {
          id: ProcessId { pid, birth: 1 },
          name: format!("Process {pid}"),
          ..Default::default()
        })
        .collect(),
    );

    top.key(KeyCode::PageDown);
    assert_eq!((top.offset, top.selected_pid()), (3, None));
    top.key(KeyCode::Char(' '));
    assert_eq!(top.selected_pid(), Some(4));
    top.key(KeyCode::Down);
    top.key(KeyCode::PageDown);
    assert_eq!((top.offset, top.selected_pid()), (5, Some(8)));
    top.key(KeyCode::PageUp);
    assert_eq!((top.offset, top.selected_pid()), (2, Some(5)));
    top.key(KeyCode::PageUp);
    top.key(KeyCode::PageUp);
    assert_eq!((top.offset, top.selected_pid()), (0, Some(1)));
  }

  #[test]
  fn clicked_process_stays_visible_on_sort_refresh_and_resize() {
    let processes = || {
      (1..=5)
        .map(|pid| Process {
          id: ProcessId { pid, birth: 1 },
          name: format!("Process {pid}"),
          stats: ProcessStats {
            cpu_percent: (pid != 1).then_some(f64::from(pid)),
            memory: Some(6 - pid as u64),
            ..Default::default()
          },
        })
        .collect::<Vec<_>>()
    };
    let mut top = Top::default();
    let mut term = Terminal::new(TestBackend::new(80, 6)).unwrap();
    let render = |term: &mut Terminal<TestBackend>, top: &mut Top| {
      term.draw(|f| top.render(f, f.area(), Block::bordered())).unwrap();
    };
    let click = |col, row| MouseEvent {
      kind: MouseEventKind::Down(MouseButton::Left),
      column: col,
      row,
      modifiers: KeyModifiers::NONE,
    };

    top.update(processes());
    render(&mut term, &mut top);
    assert_eq!(top.rows.iter().filter_map(ProcessRow::pid).collect::<Vec<_>>(), [5, 4, 3, 2, 1]);
    assert_eq!(term.backend().buffer()[(9, 4)].symbol(), "3");
    top.mouse(click(1, 2));
    assert_eq!(top.selected_pid(), Some(5));

    top.mouse(click(75, 1));
    render(&mut term, &mut top);
    assert_eq!(top.column, Column::Memory);
    assert_eq!(top.rows[4].pid(), Some(5));
    assert_eq!(top.offset, 2);
    assert_eq!(term.backend().buffer()[(9, 4)].symbol(), "5");
    assert!(term.backend().buffer()[(9, 4)].modifier.contains(Modifier::REVERSED));

    top.mouse(click(1, 4));
    render(&mut term, &mut top);
    assert_eq!(top.selected_pid(), None);
    assert!(!term.backend().buffer()[(9, 4)].modifier.contains(Modifier::REVERSED));
    top.key(KeyCode::Char(' '));
    assert_eq!(top.selected_pid(), Some(5));
    top.key(KeyCode::Char(' '));
    assert_eq!(top.selected_pid(), None);
    top.key(KeyCode::Char(' '));
    assert_eq!(top.selected_pid(), Some(5));

    term.backend_mut().resize(80, 4);
    render(&mut term, &mut top);
    assert_eq!(top.offset, 4);
    assert_eq!(term.backend().buffer()[(9, 2)].symbol(), "5");
    top.key(KeyCode::Char('4'));
    top.key(KeyCode::Char('4'));
    let mut next = processes();
    next[4].stats.cpu_percent = Some(0.0);
    top.update(next);
    render(&mut term, &mut top);
    assert_eq!(top.offset, 0);
    assert_eq!(term.backend().buffer()[(9, 2)].symbol(), "5");
    assert_eq!(top.rows[4].pid(), Some(1), "unavailable data sorts last in either direction");

    let mut next = processes();
    next[4].id.birth = 2;
    top.update(next);
    assert_eq!(top.selected_pid(), None, "a reused PID does not inherit selection");
  }

  #[test]
  fn groups_sum_counters_and_enter_toggles_the_selected_name() {
    let worker = |pid, cpu, threads| Process {
      id: ProcessId { pid, birth: 1 },
      name: "compiler".to_string(),
      stats: ProcessStats {
        cpu_time: Some(10),
        cpu_percent: Some(cpu),
        gpu_percent: Some(0.5),
        threads,
        memory: Some(1_024),
      },
    };
    let snapshot = || {
      vec![
        worker(10, 7.0, Some(2)),
        worker(20, 5.0, None),
        Process {
          name: "other".to_string(),
          stats: ProcessStats { cpu_percent: Some(10.0), ..Default::default() },
          ..worker(30, 0.0, Some(1))
        },
      ]
    };
    let mut top = Top::default();
    top.update(snapshot());
    let group = &top.rows[0];
    assert_eq!(top.rows.len(), 2);
    assert_eq!(group.label(12), "compiler [2]");
    assert_eq!(group.label(9), "comp… [2]");
    assert_eq!(group.stats.cpu_time, Some(20));
    assert_eq!(group.stats.cpu_percent, Some(12.0));
    assert_eq!(group.stats.gpu_percent, Some(1.0));
    assert_eq!(group.stats.threads, Some(2));
    assert_eq!(group.stats.memory, Some(2_048));

    top.key(KeyCode::Down);
    assert_eq!(top.selected_pid(), None);
    top.key(KeyCode::Enter);
    assert_eq!(top.rows.iter().filter_map(ProcessRow::pid).collect::<Vec<_>>(), [30, 10, 20]);
    assert_eq!(top.selected_pid(), Some(10));
    top.update(snapshot());
    assert_eq!(top.selected_pid(), Some(10));
    assert_eq!(top.rows.len(), 3);
    top.key(KeyCode::Enter);
    assert_eq!(top.rows.len(), 2);
    assert_eq!(top.selected_index(), Some(0));
    assert_eq!(top.selected_pid(), None);

    let mut top = Top::default();
    top.update(vec![worker(10, 7.0, Some(2))]);
    top.key(KeyCode::Down);
    top.update(snapshot());
    assert_eq!(top.rows.len(), 3, "a new sibling cannot hide the tracked PID");
    assert_eq!(top.selected_pid(), Some(10));
  }
}

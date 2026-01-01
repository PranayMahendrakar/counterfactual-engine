"""
Cross-Timeline Historical Counterfactual Engine
Rigorous modeling of alternative historical trajectories
Author: Pranay M
"""

import ollama
import json
import random
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
import sys

console = Console()
MODEL = "llama3.2"
DATA_DIR = Path("counterfactual_data")
DATA_DIR.mkdir(exist_ok=True)


@dataclass
class HistoricalEvent:
    """A historical event"""
    id: str
    date: str
    name: str
    description: str
    location: str
    key_actors: List[str]
    causes: List[str]
    effects: List[str]
    domain: str  # political, military, economic, technological, social, cultural
    significance: float  # 0-1 historical importance


@dataclass
class CounterfactualScenario:
    """A what-if scenario"""
    id: str
    base_event: str
    divergence_point: str
    alternative: str
    probability: float
    constraints: List[str]
    created: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Timeline:
    """A historical timeline"""
    id: str
    name: str
    description: str
    divergence_date: str
    divergence_event: str
    events: List[HistoricalEvent] = field(default_factory=list)
    parent_timeline: Optional[str] = None


class HistoricalDatabase:
    """Store historical events and timelines"""
    
    def __init__(self):
        self.db_file = DATA_DIR / "history.json"
        self.data = self._load()
    
    def _load(self) -> dict:
        if self.db_file.exists():
            return json.loads(self.db_file.read_text())
        return {"events": {}, "timelines": {"main": {"id": "main", "name": "Actual History", "events": []}}}
    
    def _save(self):
        self.db_file.write_text(json.dumps(self.data, indent=2, default=str))
    
    def add_event(self, event: HistoricalEvent, timeline_id: str = "main"):
        self.data["events"][event.id] = asdict(event)
        if timeline_id in self.data["timelines"]:
            self.data["timelines"][timeline_id].setdefault("events", []).append(event.id)
        self._save()
    
    def get_events(self, timeline_id: str = "main") -> List[dict]:
        if timeline_id not in self.data["timelines"]:
            return []
        event_ids = self.data["timelines"][timeline_id].get("events", [])
        return [self.data["events"][eid] for eid in event_ids if eid in self.data["events"]]
    
    def add_timeline(self, timeline: Timeline):
        self.data["timelines"][timeline.id] = asdict(timeline)
        self._save()


class CausalAnalyzer:
    """Analyze causal relationships in history"""
    
    def analyze_causes(self, event: dict) -> str:
        """Deep causal analysis of an event"""
        prompt = f"""Perform rigorous causal analysis of this historical event:

EVENT: {event.get('name', 'Unknown')}
DATE: {event.get('date', 'Unknown')}
DESCRIPTION: {event.get('description', '')}

Analyze:
1. **Proximate Causes**: Immediate triggers
2. **Underlying Causes**: Long-term structural factors
3. **Necessary Conditions**: What had to be true
4. **Sufficient Conditions**: What combinations caused it
5. **Contingent Factors**: Things that could have been different
6. **Key Decision Points**: Where alternatives existed
7. **Path Dependencies**: Earlier events that locked in this outcome

Use historical methodology and cite relevant historiographical frameworks."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    
    def identify_leverage_points(self, event: dict) -> str:
        """Identify points where history could have diverged"""
        prompt = f"""Identify historical leverage points for:

EVENT: {event.get('name', 'Unknown')}

Find moments where small changes could have led to different outcomes:
1. **Individual Decisions**: Key choices by actors
2. **Chance Events**: Contingent occurrences
3. **Close Calls**: Near-misses and narrow margins
4. **Structural Vulnerabilities**: Weak points in causal chains
5. **Timing Dependencies**: Moments when timing was critical

Rank by: (a) How plausible a different outcome was, (b) How consequential it would be."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


class CounterfactualGenerator:
    """Generate and analyze counterfactual scenarios"""
    
    def generate_counterfactual(self, event: dict, divergence: str) -> str:
        """Generate a rigorous counterfactual"""
        prompt = f"""Generate a rigorous historical counterfactual:

ACTUAL EVENT: {event.get('name', 'Unknown')}
DATE: {event.get('date', 'Unknown')}
DIVERGENCE POINT: {divergence}

Following methodological standards for counterfactual history:
1. **Minimal Rewrite**: Change as little as necessary
2. **Plausibility**: Only historically plausible alternatives
3. **Internal Consistency**: Alternative must be coherent
4. **Cascading Effects**: Trace consequences systematically

Generate:
1. Immediate alternative outcome (first hours/days)
2. Short-term effects (weeks/months)
3. Medium-term effects (years)
4. Long-term effects (decades)
5. Present-day implications
6. Confidence assessment for each projection"""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    
    def compare_timelines(self, timeline1: str, timeline2: str) -> str:
        """Compare two historical timelines"""
        prompt = f"""Compare these alternative histories:

TIMELINE 1:
{timeline1}

TIMELINE 2:
{timeline2}

Analyze:
1. **Key Divergences**: Where do they differ most?
2. **Convergences**: Where do they tend toward similar outcomes?
3. **Structural Stability**: Which changes are stable vs. unstable?
4. **Better/Worse**: Evaluate outcomes by various metrics
5. **Lessons**: What does the comparison teach us?"""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


class FutureImplicationAnalyzer:
    """Apply counterfactual insights to future decisions"""
    
    def extract_lessons(self, counterfactual_analysis: str) -> str:
        """Extract decision-making lessons"""
        prompt = f"""Extract lessons for future decision-making from this counterfactual analysis:

ANALYSIS:
{counterfactual_analysis[:2000]}

Identify:
1. **Leverage Points**: What types of interventions matter most?
2. **Timing Sensitivity**: When do decisions matter most?
3. **Unintended Consequences**: What patterns of unexpected effects appear?
4. **Path Dependencies**: How do early choices constrain later ones?
5. **Decision Heuristics**: What rules of thumb emerge?
6. **Warning Signs**: What indicators precede major changes?

Focus on actionable insights for present-day decisions."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    
    def scenario_planning(self, current_situation: str, decision: str) -> str:
        """Apply counterfactual thinking to future scenarios"""
        prompt = f"""Apply counterfactual reasoning to future scenario planning:

CURRENT SITUATION: {current_situation}
DECISION UNDER CONSIDERATION: {decision}

Generate multiple futures:
1. **Baseline**: What happens without intervention
2. **Intervention Scenario**: What happens with the decision
3. **Negative Shock**: What if something goes wrong
4. **Positive Surprise**: What if things go better than expected
5. **Wild Card**: An unexpected development

For each:
- Trace causal chains
- Identify key uncertainties
- Note decision points
- Assess reversibility"""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


class TimelineSimulator:
    """Simulate alternative historical trajectories"""
    
    def simulate_trajectory(self, start_event: dict, divergence: str, years: int) -> str:
        """Simulate an alternative timeline"""
        prompt = f"""Simulate an alternative historical trajectory:

STARTING POINT: {start_event.get('name', 'Unknown')} ({start_event.get('date', 'Unknown')})
DIVERGENCE: {divergence}
YEARS TO SIMULATE: {years}

Create a detailed alternative timeline with:
1. Year-by-year major events
2. Key actors and their fates
3. Technological developments
4. Social and cultural changes
5. Economic trajectories
6. Geopolitical shifts

Maintain internal consistency and historical plausibility.
Note where uncertainty increases and predictions become speculative."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


# ============= Preset Historical Events =============

def get_sample_events() -> List[HistoricalEvent]:
    """Return sample historical events"""
    return [
        HistoricalEvent(
            id="wwi_archduke",
            date="1914-06-28",
            name="Assassination of Archduke Franz Ferdinand",
            description="The heir to the Austro-Hungarian throne was assassinated in Sarajevo",
            location="Sarajevo, Bosnia",
            key_actors=["Gavrilo Princip", "Franz Ferdinand", "Sophie Duchess of Hohenberg"],
            causes=["Serbian nationalism", "Austro-Hungarian tensions", "Secret societies"],
            effects=["July Crisis", "World War I", "Fall of empires"],
            domain="political",
            significance=0.95
        ),
        HistoricalEvent(
            id="manhattan_project",
            date="1945-07-16",
            name="Trinity Nuclear Test",
            description="First detonation of a nuclear weapon",
            location="New Mexico, USA",
            key_actors=["Robert Oppenheimer", "Leslie Groves", "Einstein (letter)"],
            causes=["WWII", "Nazi nuclear fears", "Scientific advances"],
            effects=["Hiroshima", "Nagasaki", "Cold War", "Nuclear age"],
            domain="technological",
            significance=0.98
        ),
        HistoricalEvent(
            id="fall_berlin_wall",
            date="1989-11-09",
            name="Fall of the Berlin Wall",
            description="East Germany opened checkpoints, leading to wall's fall",
            location="Berlin, Germany",
            key_actors=["Günter Schabowski", "Helmut Kohl", "Mikhail Gorbachev"],
            causes=["Glasnost", "Perestroika", "East European revolutions"],
            effects=["German reunification", "End of Cold War", "EU expansion"],
            domain="political",
            significance=0.92
        )
    ]


# ============= CLI Interface =============

def show_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║    ⏳ Cross-Timeline Historical Counterfactual Engine ⏳      ║
║          Rigorous Alternative History Analysis               ║
║                    Author: Pranay M                          ║
╚══════════════════════════════════════════════════════════════╝
    """
    console.print(Panel(banner, style="bold yellow"))


def show_menu():
    table = Table(title="Counterfactual Engine", show_header=False, box=None)
    table.add_column("Option", style="cyan")
    table.add_column("Description")
    
    table.add_row("1", "📚 Load Sample Events")
    table.add_row("2", "🔍 Analyze Event Causes")
    table.add_row("3", "🎯 Find Leverage Points")
    table.add_row("4", "🔀 Generate Counterfactual")
    table.add_row("5", "⏱️  Simulate Timeline")
    table.add_row("6", "📊 Compare Timelines")
    table.add_row("7", "💡 Extract Future Lessons")
    table.add_row("8", "🔮 Scenario Planning")
    table.add_row("9", "📋 View Events")
    table.add_row("0", "🚪 Exit")
    
    console.print(table)


db = HistoricalDatabase()
current_events = {}


def load_samples():
    global current_events
    events = get_sample_events()
    for event in events:
        db.add_event(event)
        current_events[event.id] = asdict(event)
    console.print(f"[green]Loaded {len(events)} historical events[/green]")


def analyze_causes():
    if not current_events:
        console.print("[yellow]Load events first[/yellow]")
        return
    
    console.print("Available events:", ", ".join(current_events.keys()))
    event_id = Prompt.ask("Event ID")
    
    event = current_events.get(event_id)
    if not event:
        console.print("[red]Event not found[/red]")
        return
    
    analyzer = CausalAnalyzer()
    
    with Progress(SpinnerColumn(), TextColumn("Analyzing causes...")) as progress:
        task = progress.add_task("", total=None)
        analysis = analyzer.analyze_causes(event)
    
    console.print(Panel(analysis, title=f"Causal Analysis: {event['name']}"))


def find_leverage():
    if not current_events:
        console.print("[yellow]Load events first[/yellow]")
        return
    
    console.print("Available events:", ", ".join(current_events.keys()))
    event_id = Prompt.ask("Event ID")
    
    event = current_events.get(event_id)
    if not event:
        console.print("[red]Event not found[/red]")
        return
    
    analyzer = CausalAnalyzer()
    
    with Progress(SpinnerColumn(), TextColumn("Finding leverage points...")) as progress:
        task = progress.add_task("", total=None)
        points = analyzer.identify_leverage_points(event)
    
    console.print(Panel(points, title="Historical Leverage Points"))


def generate_counterfactual():
    if not current_events:
        console.print("[yellow]Load events first[/yellow]")
        return
    
    console.print("Available events:", ", ".join(current_events.keys()))
    event_id = Prompt.ask("Event ID")
    
    event = current_events.get(event_id)
    if not event:
        console.print("[red]Event not found[/red]")
        return
    
    divergence = Prompt.ask("Divergence point (what if...)")
    
    generator = CounterfactualGenerator()
    
    with Progress(SpinnerColumn(), TextColumn("Generating counterfactual...")) as progress:
        task = progress.add_task("", total=None)
        counterfactual = generator.generate_counterfactual(event, divergence)
    
    console.print(Panel(counterfactual, title=f"What If: {divergence}"))


def simulate_timeline():
    if not current_events:
        console.print("[yellow]Load events first[/yellow]")
        return
    
    console.print("Available events:", ", ".join(current_events.keys()))
    event_id = Prompt.ask("Starting event ID")
    
    event = current_events.get(event_id)
    if not event:
        console.print("[red]Event not found[/red]")
        return
    
    divergence = Prompt.ask("Divergence")
    years = int(Prompt.ask("Years to simulate", default="50"))
    
    simulator = TimelineSimulator()
    
    with Progress(SpinnerColumn(), TextColumn("Simulating timeline...")) as progress:
        task = progress.add_task("", total=None)
        timeline = simulator.simulate_trajectory(event, divergence, years)
    
    console.print(Panel(timeline, title="Alternative Timeline"))


def compare_timelines():
    timeline1 = Prompt.ask("Describe Timeline 1")
    timeline2 = Prompt.ask("Describe Timeline 2")
    
    generator = CounterfactualGenerator()
    
    with Progress(SpinnerColumn(), TextColumn("Comparing...")) as progress:
        task = progress.add_task("", total=None)
        comparison = generator.compare_timelines(timeline1, timeline2)
    
    console.print(Panel(comparison, title="Timeline Comparison"))


def extract_lessons():
    analysis = Prompt.ask("Paste counterfactual analysis (or describe scenario)")
    
    analyzer = FutureImplicationAnalyzer()
    
    with Progress(SpinnerColumn(), TextColumn("Extracting lessons...")) as progress:
        task = progress.add_task("", total=None)
        lessons = analyzer.extract_lessons(analysis)
    
    console.print(Panel(lessons, title="Lessons for Future Decisions"))


def scenario_planning():
    situation = Prompt.ask("Current situation")
    decision = Prompt.ask("Decision under consideration")
    
    analyzer = FutureImplicationAnalyzer()
    
    with Progress(SpinnerColumn(), TextColumn("Planning scenarios...")) as progress:
        task = progress.add_task("", total=None)
        scenarios = analyzer.scenario_planning(situation, decision)
    
    console.print(Panel(scenarios, title="Scenario Planning"))


def view_events():
    if not current_events:
        console.print("[yellow]No events loaded[/yellow]")
        return
    
    table = Table(title="Historical Events")
    table.add_column("ID", style="cyan")
    table.add_column("Date")
    table.add_column("Name")
    table.add_column("Domain")
    
    for eid, event in current_events.items():
        table.add_row(eid, event.get('date', ''), event.get('name', '')[:40], event.get('domain', ''))
    
    console.print(table)


def main():
    show_banner()
    
    try:
        ollama.list()
    except Exception:
        console.print("[red]Error: Ollama not running. Start with: ollama serve[/red]")
        sys.exit(1)
    
    while True:
        show_menu()
        choice = Prompt.ask("\nSelect option", default="0")
        
        actions = {
            "1": load_samples, "2": analyze_causes, "3": find_leverage,
            "4": generate_counterfactual, "5": simulate_timeline, "6": compare_timelines,
            "7": extract_lessons, "8": scenario_planning, "9": view_events
        }
        
        if choice == "0":
            console.print("[yellow]The past shapes the future! ⏳[/yellow]")
            break
        elif choice in actions:
            actions[choice]()
        else:
            console.print("[red]Invalid option[/red]")
        
        console.print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()

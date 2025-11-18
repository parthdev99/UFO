"""
Task Mining System (Log2Plan-style)

Extracts patterns from execution logs and builds task dictionary.
Implements two-level planning: high-level pattern mapping + low-level GUI grounding.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Set
from collections import Counter, defaultdict
from datetime import datetime

logger = logging.getLogger(__name__)


class TaskPattern:
    """
    Represents a task pattern extracted from logs.
    """
    
    def __init__(
        self,
        pattern_id: str,
        user_command: str,
        action_sequence: List[Dict[str, Any]],
        success_rate: float = 0.0,
        usage_count: int = 0,
        context: Optional[Dict[str, Any]] = None
    ):
        self.pattern_id = pattern_id
        self.user_command = user_command
        self.action_sequence = action_sequence
        self.success_rate = success_rate
        self.usage_count = usage_count
        self.context = context or {}
        self.created_at = datetime.now()
        self.last_used = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert pattern to dictionary"""
        return {
            "pattern_id": self.pattern_id,
            "user_command": self.user_command,
            "action_sequence": self.action_sequence,
            "success_rate": self.success_rate,
            "usage_count": self.usage_count,
            "context": self.context,
            "created_at": self.created_at.isoformat(),
            "last_used": self.last_used.isoformat() if self.last_used else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskPattern":
        """Create pattern from dictionary"""
        pattern = cls(
            pattern_id=data["pattern_id"],
            user_command=data["user_command"],
            action_sequence=data["action_sequence"],
            success_rate=data.get("success_rate", 0.0),
            usage_count=data.get("usage_count", 0),
            context=data.get("context", {})
        )
        if "created_at" in data:
            pattern.created_at = datetime.fromisoformat(data["created_at"])
        if "last_used" in data and data["last_used"]:
            pattern.last_used = datetime.fromisoformat(data["last_used"])
        return pattern


class TaskMiner:
    """
    Mines task patterns from execution logs (Log2Plan approach).
    
    Features:
    - Pattern extraction from user behavior logs
    - Task dictionary mapping commands to action sequences
    - Pattern composition (combine simple patterns)
    - User-specific pattern identification
    """
    
    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize task miner.
        
        :param cache_dir: Directory to cache task dictionary
        """
        if cache_dir is None:
            cache_dir = Path(__file__).parent / "cache" / "task_dictionary"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Task dictionary: user_command -> TaskPattern
        self.task_dictionary: Dict[str, List[TaskPattern]] = defaultdict(list)
        
        # Pattern statistics
        self.pattern_stats: Dict[str, Dict[str, Any]] = {}
        
        # Load cached dictionary
        self._load_cached_dictionary()
    
    def _load_cached_dictionary(self) -> None:
        """Load task dictionary from cache"""
        try:
            cache_file = self.cache_dir / "task_dictionary.json"
            if cache_file.exists():
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                
                for command, patterns_data in data.get("patterns", {}).items():
                    self.task_dictionary[command] = [
                        TaskPattern.from_dict(p) for p in patterns_data
                    ]
                
                self.pattern_stats = data.get("stats", {})
                self.logger.info(f"Loaded task dictionary with {len(self.task_dictionary)} command patterns")
        except Exception as e:
            self.logger.warning(f"Could not load cached task dictionary: {e}")
    
    def _save_cached_dictionary(self) -> None:
        """Save task dictionary to cache"""
        try:
            cache_file = self.cache_dir / "task_dictionary.json"
            data = {
                "patterns": {
                    command: [p.to_dict() for p in patterns]
                    for command, patterns in self.task_dictionary.items()
                },
                "stats": self.pattern_stats
            }
            
            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)
            
            self.logger.info(f"Saved task dictionary with {len(self.task_dictionary)} command patterns")
        except Exception as e:
            self.logger.warning(f"Could not save task dictionary: {e}")
    
    def mine_from_logs(
        self,
        execution_logs: List[Dict[str, Any]],
        min_occurrences: int = 2
    ) -> Dict[str, List[TaskPattern]]:
        """
        Mine task patterns from execution logs.
        
        :param execution_logs: List of execution log entries
        :param min_occurrences: Minimum occurrences to consider a pattern
        :return: Dictionary of mined patterns
        """
        # Group logs by user command
        command_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        
        for log in execution_logs:
            user_command = log.get("user_command") or log.get("request") or log.get("goal", "unknown")
            command_groups[user_command].append(log)
        
        # Extract patterns for each command
        mined_patterns = {}
        
        for command, logs in command_groups.items():
            if len(logs) >= min_occurrences:
                patterns = self._extract_patterns_for_command(command, logs)
                if patterns:
                    mined_patterns[command] = patterns
                    self.task_dictionary[command].extend(patterns)
        
        # Update statistics
        self._update_statistics()
        
        # Save to cache
        self._save_cached_dictionary()
        
        self.logger.info(f"Mined {sum(len(p) for p in mined_patterns.values())} patterns from {len(execution_logs)} logs")
        return mined_patterns
    
    def _extract_patterns_for_command(
        self,
        command: str,
        logs: List[Dict[str, Any]]
    ) -> List[TaskPattern]:
        """Extract patterns for a specific user command"""
        patterns = []
        
        # Group by action sequence similarity
        sequence_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        
        for log in logs:
            actions = log.get("actions", [])
            if not actions:
                continue
            
            # Create sequence signature
            sequence_key = self._create_sequence_signature(actions)
            sequence_groups[sequence_key].append(log)
        
        # Create patterns from sequence groups
        for sequence_key, group_logs in sequence_groups.items():
            if len(group_logs) >= 2:  # At least 2 occurrences
                # Use most successful execution as template
                template_log = max(
                    group_logs,
                    key=lambda l: 1.0 if l.get("success", False) else 0.0
                )
                
                pattern = TaskPattern(
                    pattern_id=f"pattern_{len(patterns)}",
                    user_command=command,
                    action_sequence=template_log.get("actions", []),
                    success_rate=sum(1 for l in group_logs if l.get("success", False)) / len(group_logs),
                    usage_count=len(group_logs),
                    context={
                        "application": template_log.get("application"),
                        "device": template_log.get("device_id"),
                        "capabilities": template_log.get("capabilities", [])
                    }
                )
                patterns.append(pattern)
        
        return patterns
    
    def _create_sequence_signature(self, actions: List[Dict[str, Any]]) -> str:
        """Create signature for action sequence"""
        # Use action types and order
        action_types = [a.get("action", "unknown") for a in actions]
        return "->".join(action_types)
    
    def find_pattern(
        self,
        user_command: str,
        context: Optional[Dict[str, Any]] = None,
        min_success_rate: float = 0.7
    ) -> Optional[TaskPattern]:
        """
        Find best matching pattern for user command.
        
        :param user_command: User command to match
        :param context: Current context (application, device, etc.)
        :param min_success_rate: Minimum success rate
        :return: Best matching pattern or None
        """
        # Normalize command
        normalized_command = self._normalize_command(user_command)
        
        # Find patterns for this command
        patterns = self.task_dictionary.get(normalized_command, [])
        
        if not patterns:
            # Try fuzzy matching
            patterns = self._fuzzy_match_patterns(user_command)
        
        # Filter by success rate and context
        filtered_patterns = [
            p for p in patterns
            if p.success_rate >= min_success_rate
        ]
        
        if context:
            # Score patterns by context match
            scored_patterns = [
                (self._score_context_match(p, context), p)
                for p in filtered_patterns
            ]
            scored_patterns.sort(key=lambda x: x[0], reverse=True)
            filtered_patterns = [p for _, p in scored_patterns]
        
        if filtered_patterns:
            best_pattern = filtered_patterns[0]
            best_pattern.last_used = datetime.now()
            best_pattern.usage_count += 1
            self._save_cached_dictionary()
            return best_pattern
        
        return None
    
    def _normalize_command(self, command: str) -> str:
        """Normalize user command for matching"""
        # Simple normalization: lowercase, remove special chars
        return command.lower().strip()
    
    def _fuzzy_match_patterns(self, command: str) -> List[TaskPattern]:
        """Find patterns with fuzzy command matching"""
        normalized = self._normalize_command(command)
        command_words = set(normalized.split())
        
        matching_patterns = []
        
        for cmd, patterns in self.task_dictionary.items():
            cmd_words = set(cmd.split())
            # Calculate word overlap
            overlap = len(command_words & cmd_words) / max(len(command_words), 1)
            if overlap >= 0.5:  # At least 50% word overlap
                matching_patterns.extend(patterns)
        
        return matching_patterns
    
    def _score_context_match(
        self,
        pattern: TaskPattern,
        context: Dict[str, Any]
    ) -> float:
        """Score pattern by context match"""
        score = 0.0
        pattern_context = pattern.context
        
        # Application match
        if context.get("application") == pattern_context.get("application"):
            score += 0.5
        
        # Device/capability match
        context_caps = set(context.get("capabilities", []))
        pattern_caps = set(pattern_context.get("capabilities", []))
        if pattern_caps:
            overlap = len(context_caps & pattern_caps) / len(pattern_caps)
            score += 0.3 * overlap
        
        # Success rate bonus
        score += 0.2 * pattern.success_rate
        
        return score
    
    def compose_patterns(
        self,
        pattern_ids: List[str]
    ) -> Optional[TaskPattern]:
        """
        Compose multiple patterns into a single pattern.
        
        :param pattern_ids: List of pattern IDs to compose
        :return: Composed pattern or None
        """
        patterns = []
        for pattern_id in pattern_ids:
            # Find pattern in dictionary
            for cmd, cmd_patterns in self.task_dictionary.items():
                for p in cmd_patterns:
                    if p.pattern_id == pattern_id:
                        patterns.append(p)
                        break
        
        if not patterns:
            return None
        
        # Combine action sequences
        combined_actions = []
        for pattern in patterns:
            combined_actions.extend(pattern.action_sequence)
        
        # Combine contexts
        combined_context = {}
        for pattern in patterns:
            combined_context.update(pattern.context)
        
        composed = TaskPattern(
            pattern_id=f"composed_{len(patterns)}",
            user_command=" + ".join([p.user_command for p in patterns]),
            action_sequence=combined_actions,
            success_rate=sum(p.success_rate for p in patterns) / len(patterns),
            usage_count=sum(p.usage_count for p in patterns),
            context=combined_context
        )
        
        return composed
    
    def _update_statistics(self) -> None:
        """Update pattern statistics"""
        total_patterns = sum(len(patterns) for patterns in self.task_dictionary.values())
        total_commands = len(self.task_dictionary)
        
        avg_success_rate = 0.0
        if total_patterns > 0:
            all_rates = [
                p.success_rate
                for patterns in self.task_dictionary.values()
                for p in patterns
            ]
            avg_success_rate = sum(all_rates) / len(all_rates) if all_rates else 0.0
        
        self.pattern_stats = {
            "total_patterns": total_patterns,
            "total_commands": total_commands,
            "average_success_rate": avg_success_rate,
            "last_updated": datetime.now().isoformat()
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get mining statistics"""
        return self.pattern_stats.copy()


class TwoLevelPlanner:
    """
    Two-level planner: high-level pattern mapping + low-level GUI grounding.
    
    Implements Log2Plan approach:
    1. High-level: Map user request to task dictionary patterns
    2. Low-level: Ground patterns to real-time GUI context
    """
    
    def __init__(self, task_miner: Optional[TaskMiner] = None):
        """
        Initialize two-level planner.
        
        :param task_miner: Task miner instance
        """
        self.task_miner = task_miner or TaskMiner()
        self.logger = logging.getLogger(__name__)
    
    async def plan(
        self,
        user_request: str,
        current_gui_context: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Generate plan using two-level approach.
        
        :param user_request: User's natural language request
        :param current_gui_context: Current GUI state/context
        :param context: Additional context (application, device, etc.)
        :return: Plan dictionary with high-level pattern and low-level actions
        """
        try:
            # Level 1: High-level pattern mapping
            pattern = self.task_miner.find_pattern(user_request, context)
            
            if not pattern:
                self.logger.warning(f"No pattern found for: {user_request}")
                return None
            
            # Level 2: Low-level GUI grounding
            grounded_actions = self._ground_pattern_to_gui(
                pattern,
                current_gui_context
            )
            
            return {
                "pattern": pattern.to_dict(),
                "grounded_actions": grounded_actions,
                "planning_method": "two_level"
            }
            
        except Exception as e:
            self.logger.error(f"Two-level planning failed: {e}", exc_info=True)
            return None
    
    def _ground_pattern_to_gui(
        self,
        pattern: TaskPattern,
        gui_context: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Ground pattern actions to real-time GUI context.
        
        :param pattern: Task pattern
        :param gui_context: Current GUI state
        :return: List of grounded actions
        """
        grounded_actions = []
        
        for action_template in pattern.action_sequence:
            # Ground action with GUI context
            grounded = self._ground_single_action(action_template, gui_context)
            if grounded:
                grounded_actions.append(grounded)
        
        return grounded_actions
    
    def _ground_single_action(
        self,
        action_template: Dict[str, Any],
        gui_context: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Ground a single action template to GUI context"""
        grounded = action_template.copy()
        
        # Update parameters based on GUI context
        parameters = grounded.get("parameters", {})
        
        # If action references UI elements, try to find them in current GUI
        if "control_id" in parameters:
            control_id = parameters["control_id"]
            # Try to find control in GUI context
            ui_elements = gui_context.get("ui_elements", [])
            for element in ui_elements:
                if element.get("id") == control_id:
                    # Update with current element info
                    parameters.update({
                        "name": element.get("name"),
                        "control_type": element.get("control_type"),
                        "rectangle": element.get("rectangle")
                    })
                    break
        
        grounded["parameters"] = parameters
        grounded["source"] = "two_level_grounded"
        
        return grounded


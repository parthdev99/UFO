"""
Domain Learner (PSALM + Orcust-style)

Learns action preconditions and effects from execution feedback.
Enhanced with:
- Principle-constrained reward modeling (Orcust)
- Online trajectory construction
- Interpretable reward signals
"""

import logging
import json
from typing import Dict, List, Optional, Any, Set, Tuple
from pathlib import Path
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class RewardPrinciple(Enum):
    """Interpretable reward principles"""
    TASK_COMPLETION = "task_completion"
    EFFICIENCY = "efficiency"
    ACCURACY = "accuracy"
    RELIABILITY = "reliability"


class DomainLearner:
    """
    Learns domain models from execution feedback (PSALM approach).
    
    Iteratively refines action preconditions and effects based on:
    - Execution traces
    - Success/failure outcomes
    - Observed state changes
    """
    
    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize domain learner.
        
        :param cache_dir: Directory to cache learned domains
        """
        self.cache_dir = cache_dir or Path(__file__).parent / "cache" / "learned_domains"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Learned action models
        self.action_models: Dict[str, Dict[str, Any]] = {}
        
        # Execution traces
        self.execution_traces: List[Dict[str, Any]] = []
        
        # Online trajectory construction
        self.trajectories: List[Dict[str, Any]] = []
        self.trajectory_cache_dir = self.cache_dir / "trajectories"
        self.trajectory_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Reward modeling
        self.reward_models: Dict[str, Dict[str, float]] = {}  # action -> principle -> reward
        
        # Load cached models
        self._load_cached_models()
    
    def _load_cached_models(self) -> None:
        """Load previously learned action models from cache"""
        try:
            cache_file = self.cache_dir / "action_models.json"
            if cache_file.exists():
                with open(cache_file, 'r') as f:
                    self.action_models = json.load(f)
                self.logger.info(f"Loaded {len(self.action_models)} cached action models")
        except Exception as e:
            self.logger.warning(f"Could not load cached models: {e}")
    
    def _save_cached_models(self) -> None:
        """Save learned action models to cache"""
        try:
            cache_file = self.cache_dir / "action_models.json"
            with open(cache_file, 'w') as f:
                json.dump(self.action_models, f, indent=2)
            self.logger.info(f"Saved {len(self.action_models)} action models to cache")
        except Exception as e:
            self.logger.warning(f"Could not save cached models: {e}")
    
    def record_execution(
        self,
        action: str,
        parameters: Dict[str, Any],
        pre_state: Dict[str, Any],
        post_state: Dict[str, Any],
        success: bool,
        error: Optional[str] = None
    ) -> None:
        """
        Record an action execution for learning.
        
        :param action: Action name
        :param parameters: Action parameters
        :param pre_state: State before action execution
        :param post_state: State after action execution
        :param success: Whether action succeeded
        :param error: Error message if failed
        """
        trace = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "parameters": parameters,
            "pre_state": pre_state,
            "post_state": post_state,
            "success": success,
            "error": error
        }
        
        self.execution_traces.append(trace)
        
        # Calculate principle-constrained rewards
        rewards = self._calculate_rewards(trace)
        trace["rewards"] = rewards
        
        # Update action model with reward feedback
        self._update_action_model(trace, rewards)
        
        # Add to online trajectory construction
        self._add_to_trajectory(trace)
        
        # Save periodically
        if len(self.execution_traces) % 10 == 0:
            self._save_cached_models()
            self._save_trajectories()
    
    def _calculate_rewards(self, trace: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate principle-constrained rewards (Orcust approach).
        
        :param trace: Execution trace
        :return: Dictionary of principle -> reward value
        """
        rewards = {}
        
        # Task completion reward
        rewards[RewardPrinciple.TASK_COMPLETION.value] = 1.0 if trace["success"] else 0.0
        
        # Efficiency reward (inverse of execution time, simplified)
        # In practice, would measure actual execution time
        execution_time = trace.get("execution_time", 1.0)
        rewards[RewardPrinciple.EFFICIENCY.value] = 1.0 / max(execution_time, 0.1)
        
        # Accuracy reward (based on state change correctness)
        state_change_correctness = self._assess_state_change_correctness(
            trace["pre_state"],
            trace["post_state"],
            trace["success"]
        )
        rewards[RewardPrinciple.ACCURACY.value] = state_change_correctness
        
        # Reliability reward (consistency across executions)
        action = trace["action"]
        if action in self.action_models:
            model = self.action_models[action]
            total = model["success_count"] + model["failure_count"]
            if total > 0:
                reliability = model["success_count"] / total
            else:
                reliability = 0.5  # Default for new actions
        else:
            reliability = 0.5
        rewards[RewardPrinciple.RELIABILITY.value] = reliability
        
        return rewards
    
    def _assess_state_change_correctness(
        self,
        pre_state: Dict[str, Any],
        post_state: Dict[str, Any],
        success: bool
    ) -> float:
        """Assess correctness of state changes"""
        if not success:
            return 0.0
        
        # Check if state changes are meaningful
        changes = sum(1 for key in post_state if pre_state.get(key) != post_state.get(key))
        if changes > 0:
            return 1.0
        else:
            return 0.5  # No state change but succeeded (might be read-only action)
    
    def _update_action_model(
        self,
        trace: Dict[str, Any],
        rewards: Dict[str, float]
    ) -> None:
        """
        Update action model based on execution trace and rewards.
        
        :param trace: Execution trace
        :param rewards: Principle-constrained rewards
        """
        action = trace["action"]
        
        if action not in self.action_models:
            self.action_models[action] = {
                "preconditions": set(),
                "effects": set(),
                "success_count": 0,
                "failure_count": 0,
                "examples": [],
                "reward_history": []
            }
        
        model = self.action_models[action]
        
        # Update reward models
        if action not in self.reward_models:
            self.reward_models[action] = {}
        
        for principle, reward_value in rewards.items():
            if principle not in self.reward_models[action]:
                self.reward_models[action][principle] = []
            
            self.reward_models[action][principle].append(reward_value)
            
            # Keep only recent rewards (last 100)
            if len(self.reward_models[action][principle]) > 100:
                self.reward_models[action][principle] = self.reward_models[action][principle][-100:]
        
        if trace["success"]:
            model["success_count"] += 1
            
            # Learn effects from state changes
            effects = self._extract_effects(trace["pre_state"], trace["post_state"])
            model["effects"].update(effects)
        else:
            model["failure_count"] += 1
            
            # Learn preconditions from failures
            preconditions = self._infer_preconditions(trace["pre_state"], trace["error"])
            model["preconditions"].update(preconditions)
        
        # Store example with rewards
        model["examples"].append({
            "parameters": trace["parameters"],
            "success": trace["success"],
            "rewards": rewards,
            "timestamp": trace["timestamp"]
        })
        
        # Store reward history
        model["reward_history"].append({
            "rewards": rewards,
            "timestamp": trace["timestamp"]
        })
        
        # Keep only recent examples
        if len(model["examples"]) > 100:
            model["examples"] = model["examples"][-100:]
        if len(model["reward_history"]) > 100:
            model["reward_history"] = model["reward_history"][-100:]
    
    def _extract_effects(
        self,
        pre_state: Dict[str, Any],
        post_state: Dict[str, Any]
    ) -> Set[str]:
        """
        Extract action effects from state changes.
        
        :param pre_state: State before action
        :param post_state: State after action
        :return: Set of effect predicates
        """
        effects = set()
        
        # Compare states and identify changes
        for key in post_state:
            if key not in pre_state:
                # New state variable
                effects.add(f"({key} {' '.join(str(v) for v in (post_state[key] if isinstance(post_state[key], list) else [post_state[key]]))})")
            elif pre_state[key] != post_state[key]:
                # Changed state variable
                effects.add(f"(not ({key} {' '.join(str(v) for v in (pre_state[key] if isinstance(pre_state[key], list) else [pre_state[key]]))}))")
                effects.add(f"({key} {' '.join(str(v) for v in (post_state[key] if isinstance(post_state[key], list) else [post_state[key]]))})")
        
        return effects
    
    def _infer_preconditions(
        self,
        pre_state: Dict[str, Any],
        error: Optional[str]
    ) -> Set[str]:
        """
        Infer preconditions from failed executions.
        
        :param pre_state: State before failed action
        :param error: Error message
        :return: Set of inferred preconditions
        """
        preconditions = set()
        
        # Analyze error to infer missing preconditions
        if error:
            error_lower = error.lower()
            
            # Common error patterns
            if "not found" in error_lower or "missing" in error_lower:
                # Might need resource to exist
                preconditions.add("(resource-available)")
            elif "permission" in error_lower or "access" in error_lower:
                # Might need permissions
                preconditions.add("(has-permission)")
            elif "busy" in error_lower or "locked" in error_lower:
                # Might need resource to be available
                preconditions.add("(resource-available)")
        
        return preconditions
    
    def _add_to_trajectory(self, trace: Dict[str, Any]) -> None:
        """
        Add trace to online trajectory construction.
        
        Groups traces into structured GUI interaction trajectories.
        """
        # Find or create current trajectory
        if not self.trajectories or self.trajectories[-1].get("completed", False):
            # Start new trajectory
            self.trajectories.append({
                "trajectory_id": f"traj_{len(self.trajectories)}",
                "start_time": trace["timestamp"],
                "actions": [],
                "completed": False
            })
        
        current_trajectory = self.trajectories[-1]
        current_trajectory["actions"].append(trace)
        
        # Mark trajectory as completed if task succeeded
        if trace.get("success") and len(current_trajectory["actions"]) > 1:
            current_trajectory["completed"] = True
            current_trajectory["end_time"] = trace["timestamp"]
            current_trajectory["total_reward"] = sum(
                sum(r.values()) for r in [a.get("rewards", {}) for a in current_trajectory["actions"]]
            )
    
    def _save_trajectories(self) -> None:
        """Save trajectories to cache"""
        try:
            # Save recent trajectories
            recent_trajectories = self.trajectories[-50:]  # Last 50 trajectories
            
            for trajectory in recent_trajectories:
                traj_file = self.trajectory_cache_dir / f"{trajectory['trajectory_id']}.json"
                with open(traj_file, 'w') as f:
                    json.dump(trajectory, f, indent=2, default=str)
            
            self.logger.info(f"Saved {len(recent_trajectories)} trajectories")
        except Exception as e:
            self.logger.warning(f"Could not save trajectories: {e}")
    
    def get_trajectories(
        self,
        action: Optional[str] = None,
        min_reward: float = 0.0,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get structured trajectories.
        
        :param action: Filter by action name
        :param min_reward: Minimum total reward
        :param limit: Maximum number of trajectories
        :return: List of trajectories
        """
        filtered = self.trajectories
        
        if action:
            filtered = [
                t for t in filtered
                if any(a.get("action") == action for a in t.get("actions", []))
            ]
        
        if min_reward > 0:
            filtered = [
                t for t in filtered
                if t.get("total_reward", 0.0) >= min_reward
            ]
        
        # Sort by reward (descending)
        filtered.sort(key=lambda t: t.get("total_reward", 0.0), reverse=True)
        
        if limit:
            filtered = filtered[:limit]
        
        return filtered
    
    def get_average_reward(
        self,
        action: str,
        principle: Optional[RewardPrinciple] = None
    ) -> float:
        """
        Get average reward for an action.
        
        :param action: Action name
        :param principle: Reward principle (None for overall average)
        :return: Average reward value
        """
        if action not in self.reward_models:
            return 0.0
        
        if principle:
            rewards = self.reward_models[action].get(principle.value, [])
            return sum(rewards) / len(rewards) if rewards else 0.0
        else:
            # Overall average across all principles
            all_rewards = []
            for principle_rewards in self.reward_models[action].values():
                all_rewards.extend(principle_rewards)
            return sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    
    def get_action_model(self, action: str) -> Optional[Dict[str, Any]]:
        """
        Get learned model for an action.
        
        :param action: Action name
        :return: Action model or None if not learned
        """
        if action not in self.action_models:
            return None
        
        model = self.action_models[action].copy()
        
        # Convert sets to lists for JSON serialization
        model["preconditions"] = list(model["preconditions"])
        model["effects"] = list(model["effects"])
        
        return model
    
    def refine_domain(
        self,
        domain_str: str,
        action_name: str
    ) -> str:
        """
        Refine domain definition with learned action model.
        
        :param domain_str: Original domain string
        :param action_name: Action to refine
        :return: Refined domain string
        """
        model = self.get_action_model(action_name)
        if not model:
            return domain_str
        
        # For now, return original domain
        # Full implementation would update action definition with learned preconditions/effects
        self.logger.info(f"Refining domain for action {action_name} with learned model")
        
        return domain_str
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get learning statistics"""
        total_traces = len(self.execution_traces)
        total_actions = len(self.action_models)
        
        success_rate = {}
        for action, model in self.action_models.items():
            total = model["success_count"] + model["failure_count"]
            if total > 0:
                success_rate[action] = model["success_count"] / total
        
        # Calculate average rewards
        avg_rewards = {}
        for action in self.action_models.keys():
            avg_rewards[action] = {
                principle.value: self.get_average_reward(action, principle)
                for principle in RewardPrinciple
            }
        
        return {
            "total_traces": total_traces,
            "learned_actions": total_actions,
            "success_rates": success_rate,
            "cached_models": len(self.action_models),
            "trajectories": len(self.trajectories),
            "average_rewards": avg_rewards
        }


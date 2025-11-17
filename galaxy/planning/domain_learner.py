"""
Domain Learner (PSALM-style)

Learns action preconditions and effects from execution feedback.
Refines domain models iteratively based on observed outcomes.
"""

import logging
import json
from typing import Dict, List, Optional, Any, Set
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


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
        
        # Update action model
        self._update_action_model(trace)
        
        # Save periodically
        if len(self.execution_traces) % 10 == 0:
            self._save_cached_models()
    
    def _update_action_model(self, trace: Dict[str, Any]) -> None:
        """
        Update action model based on execution trace.
        
        :param trace: Execution trace
        """
        action = trace["action"]
        
        if action not in self.action_models:
            self.action_models[action] = {
                "preconditions": set(),
                "effects": set(),
                "success_count": 0,
                "failure_count": 0,
                "examples": []
            }
        
        model = self.action_models[action]
        
        if trace["success"]:
            model["success_count"] += 1
            
            # Learn effects from state changes
            effects = self._extract_effects(trace["pre_state"], trace["post_state"])
            model["effects"].update(effects)
        else:
            model["failure_count"] += 1
            
            # Learn preconditions from failures
            # If action failed, preconditions might be missing
            preconditions = self._infer_preconditions(trace["pre_state"], trace["error"])
            model["preconditions"].update(preconditions)
        
        # Store example (limit to recent examples)
        model["examples"].append({
            "parameters": trace["parameters"],
            "success": trace["success"],
            "timestamp": trace["timestamp"]
        })
        
        # Keep only recent examples
        if len(model["examples"]) > 100:
            model["examples"] = model["examples"][-100:]
    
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
        
        return {
            "total_traces": total_traces,
            "learned_actions": total_actions,
            "success_rates": success_rate,
            "cached_models": len(self.action_models)
        }


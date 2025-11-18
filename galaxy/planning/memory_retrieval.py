"""
Active Memory Retrieval (PAL-UI Style)

Implements adaptive retrieval of past observations during planning.
Uses dual-level summarization: high-level trajectory summaries + low-level specific observations.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class MemoryRetrieval:
    """
    PAL-UI style active memory retrieval system.
    
    Features:
    - Dual-level summarization (high-level trajectory + low-level observations)
    - Adaptive retrieval based on current task similarity
    - Semantic search for relevant past states
    """
    
    def __init__(self, llm_client=None, cache_dir: Optional[Path] = None):
        """
        Initialize memory retrieval system.
        
        :param llm_client: LLM client for summarization (optional)
        :param cache_dir: Directory to cache summaries
        """
        self.llm_client = llm_client
        if cache_dir is None:
            cache_dir = Path(__file__).parent / "cache" / "memory_summaries"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Store summaries
        self.high_level_summaries: List[Dict[str, Any]] = []
        self.low_level_observations: List[Dict[str, Any]] = []
    
    async def summarize_trajectory(
        self,
        execution_trace: List[Dict[str, Any]],
        trajectory_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create dual-level summary of execution trajectory.
        
        :param execution_trace: List of execution steps
        :param trajectory_id: Unique identifier for trajectory
        :return: Summary dictionary with high-level and low-level summaries
        """
        if not trajectory_id:
            trajectory_id = f"trajectory_{datetime.now().isoformat()}"
        
        # High-level summary: entire trajectory overview
        high_level = await self._create_high_level_summary(execution_trace)
        
        # Low-level summary: specific observations for key decision points
        low_level = self._create_low_level_observations(execution_trace)
        
        summary = {
            "trajectory_id": trajectory_id,
            "high_level_summary": high_level,
            "low_level_observations": low_level,
            "timestamp": datetime.now().isoformat(),
            "trace_length": len(execution_trace)
        }
        
        # Store summaries
        self.high_level_summaries.append(summary)
        self.low_level_observations.extend(low_level)
        
        return summary
    
    async def _create_high_level_summary(
        self,
        execution_trace: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Create high-level summary of entire trajectory.
        
        :param execution_trace: Execution trace
        :return: High-level summary dictionary
        """
        if self.llm_client:
            # Use LLM for summarization
            try:
                prompt = self._build_summarization_prompt(execution_trace)
                summary_text = await self.llm_client.query(prompt)
                return {
                    "summary": summary_text,
                    "method": "llm"
                }
            except Exception as e:
                self.logger.warning(f"LLM summarization failed: {e}, using rule-based")
        
        # Rule-based summarization fallback
        actions = [step.get("action", "unknown") for step in execution_trace]
        goal = execution_trace[0].get("goal", "unknown") if execution_trace else "unknown"
        success = any(step.get("success", False) for step in execution_trace)
        
        summary = {
            "goal": goal,
            "action_count": len(actions),
            "action_sequence": " -> ".join(actions[:10]),  # First 10 actions
            "success": success,
            "method": "rule_based"
        }
        
        return summary
    
    def _create_low_level_observations(
        self,
        execution_trace: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extract specific observations for key decision points.
        
        :param execution_trace: Execution trace
        :return: List of observation dictionaries
        """
        observations = []
        
        # Identify key decision points (state changes, errors, successes)
        for i, step in enumerate(execution_trace):
            # Check if this is a key decision point
            if self._is_key_decision_point(step, i, execution_trace):
                observation = {
                    "step": i,
                    "action": step.get("action", "unknown"),
                    "screenshot": step.get("screenshot"),
                    "observation": step.get("observation", ""),
                    "state": step.get("state", {}),
                    "context": self._extract_context(step, execution_trace, i),
                    "timestamp": step.get("timestamp", datetime.now().isoformat())
                }
                observations.append(observation)
        
        return observations
    
    def _is_key_decision_point(
        self,
        step: Dict[str, Any],
        index: int,
        trace: List[Dict[str, Any]]
    ) -> bool:
        """Determine if step is a key decision point"""
        # Key decision points:
        # 1. First step
        # 2. Steps with state changes
        # 3. Steps with errors
        # 4. Steps with successes
        # 5. Steps before branching decisions
        
        if index == 0:
            return True
        
        if step.get("error") or step.get("success"):
            return True
        
        if step.get("state_change"):
            return True
        
        # Check if next step has different application/device
        if index < len(trace) - 1:
            next_step = trace[index + 1]
            if (step.get("application") != next_step.get("application") or
                step.get("device_id") != next_step.get("device_id")):
                return True
        
        return False
    
    def _extract_context(
        self,
        step: Dict[str, Any],
        trace: List[Dict[str, Any]],
        index: int
    ) -> Dict[str, Any]:
        """Extract context around a decision point"""
        context = {
            "previous_actions": [],
            "current_state": step.get("state", {}),
            "next_actions": []
        }
        
        # Previous actions (last 3)
        if index > 0:
            context["previous_actions"] = [
                t.get("action") for t in trace[max(0, index-3):index]
            ]
        
        # Next actions (next 3)
        if index < len(trace) - 1:
            context["next_actions"] = [
                t.get("action") for t in trace[index+1:min(len(trace), index+4)]
            ]
        
        return context
    
    async def retrieve_relevant_observations(
        self,
        current_task: str,
        current_state: Dict[str, Any],
        max_observations: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant past observations for current planning context.
        
        :param current_task: Current task description
        :param current_state: Current state
        :param max_observations: Maximum number of observations to retrieve
        :return: List of relevant observations
        """
        # Calculate similarity scores
        scored_observations = []
        
        for obs in self.low_level_observations:
            similarity = self._calculate_similarity(
                current_task,
                current_state,
                obs
            )
            scored_observations.append((similarity, obs))
        
        # Sort by similarity (descending)
        scored_observations.sort(key=lambda x: x[0], reverse=True)
        
        # Return top observations
        return [obs for _, obs in scored_observations[:max_observations]]
    
    def _calculate_similarity(
        self,
        current_task: str,
        current_state: Dict[str, Any],
        observation: Dict[str, Any]
    ) -> float:
        """
        Calculate similarity between current context and observation.
        
        :param current_task: Current task
        :param current_state: Current state
        :param observation: Past observation
        :return: Similarity score (0.0 to 1.0)
        """
        similarity = 0.0
        
        # Task similarity (simple keyword matching)
        obs_action = observation.get("action", "").lower()
        task_lower = current_task.lower()
        
        # Check for common keywords
        task_words = set(task_lower.split())
        action_words = set(obs_action.split())
        common_words = task_words & action_words
        
        if task_words:
            similarity += 0.4 * (len(common_words) / len(task_words))
        
        # State similarity
        obs_state = observation.get("state", {})
        state_similarity = self._compare_states(current_state, obs_state)
        similarity += 0.3 * state_similarity
        
        # Application/device similarity
        if (current_state.get("application") == obs_state.get("application") or
            current_state.get("device_id") == obs_state.get("device_id")):
            similarity += 0.3
        
        return min(similarity, 1.0)
    
    def _compare_states(
        self,
        state1: Dict[str, Any],
        state2: Dict[str, Any]
    ) -> float:
        """Compare two states and return similarity score"""
        if not state1 or not state2:
            return 0.0
        
        common_keys = set(state1.keys()) & set(state2.keys())
        if not common_keys:
            return 0.0
        
        matching_values = sum(
            1 for key in common_keys
            if state1[key] == state2[key]
        )
        
        return matching_values / max(len(common_keys), 1)
    
    def _build_summarization_prompt(self, execution_trace: List[Dict[str, Any]]) -> str:
        """Build prompt for LLM summarization"""
        actions_str = "\n".join([
            f"Step {i+1}: {step.get('action', 'unknown')} - {step.get('observation', '')[:100]}"
            for i, step in enumerate(execution_trace[:20])  # First 20 steps
        ])
        
        return f"""Summarize the following execution trajectory:

Actions:
{actions_str}

Provide a concise summary of:
1. The goal/task being accomplished
2. Key steps taken
3. Outcome (success/failure)
4. Important observations or challenges encountered

Summary:"""


"""
Skill Type Definitions

Defines skill hierarchy and skill data structures.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
from datetime import datetime


class SkillType(Enum):
    """Skill hierarchy levels"""
    EXECUTION = "execution"  # Low-level actions
    CORE = "core"  # Task-level patterns
    META = "meta"  # Workflow patterns


@dataclass
class Skill:
    """
    Represents a skill in the hierarchy.
    
    Skills are reusable action patterns extracted from successful executions.
    """
    skill_id: str
    skill_type: SkillType
    name: str
    description: str
    
    # Action sequence this skill represents
    action_sequence: List[Dict[str, Any]]
    
    # Preconditions: what must be true before skill can execute
    preconditions: Set[str] = field(default_factory=set)
    
    # Effects: what becomes true after skill executes
    effects: Set[str] = field(default_factory=set)
    
    # Success metrics
    success_count: int = 0
    failure_count: int = 0
    success_rate: float = 0.0
    
    # Context information
    application: Optional[str] = None  # Application this skill is for (UFO²)
    device_capabilities: List[str] = field(default_factory=list)  # Required capabilities (UFO³)
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    last_used: Optional[datetime] = None
    usage_count: int = 0
    
    # Composition: meta skills can be composed of core/execution skills
    composed_of: List[str] = field(default_factory=list)  # Skill IDs
    
    # Examples: successful execution traces
    examples: List[Dict[str, Any]] = field(default_factory=list)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Calculate success rate"""
        total = self.success_count + self.failure_count
        if total > 0:
            self.success_rate = self.success_count / total
    
    def record_usage(self, success: bool) -> None:
        """Record skill usage and update success rate"""
        self.usage_count += 1
        self.last_used = datetime.now()
        
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1
        
        # Recalculate success rate
        total = self.success_count + self.failure_count
        if total > 0:
            self.success_rate = self.success_count / total
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert skill to dictionary for serialization"""
        return {
            "skill_id": self.skill_id,
            "skill_type": self.skill_type.value,
            "name": self.name,
            "description": self.description,
            "action_sequence": self.action_sequence,
            "preconditions": list(self.preconditions),
            "effects": list(self.effects),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
            "application": self.application,
            "device_capabilities": self.device_capabilities,
            "created_at": self.created_at.isoformat(),
            "last_used": self.last_used.isoformat() if self.last_used else None,
            "usage_count": self.usage_count,
            "composed_of": self.composed_of,
            "examples": self.examples,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Skill":
        """Create skill from dictionary"""
        skill = cls(
            skill_id=data["skill_id"],
            skill_type=SkillType(data["skill_type"]),
            name=data["name"],
            description=data["description"],
            action_sequence=data["action_sequence"],
            preconditions=set(data.get("preconditions", [])),
            effects=set(data.get("effects", [])),
            success_count=data.get("success_count", 0),
            failure_count=data.get("failure_count", 0),
            application=data.get("application"),
            device_capabilities=data.get("device_capabilities", []),
            composed_of=data.get("composed_of", []),
            examples=data.get("examples", []),
            metadata=data.get("metadata", {})
        )
        
        # Set timestamps
        if "created_at" in data:
            skill.created_at = datetime.fromisoformat(data["created_at"])
        if "last_used" in data and data["last_used"]:
            skill.last_used = datetime.fromisoformat(data["last_used"])
        
        skill.usage_count = data.get("usage_count", 0)
        skill.__post_init__()  # Recalculate success rate
        
        return skill


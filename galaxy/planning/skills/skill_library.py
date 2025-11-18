"""
Skill Library

Storage and retrieval system for hierarchical skills.
Persists skills to disk and provides efficient lookup.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Any
from datetime import datetime

from galaxy.planning.skills.skill_types import Skill, SkillType

logger = logging.getLogger(__name__)


class SkillLibrary:
    """
    Library for storing and retrieving hierarchical skills.
    
    Supports:
    - Skill storage and persistence
    - Skill lookup by type, application, capabilities
    - Skill composition (meta skills from core/execution skills)
    - Success rate tracking
    """
    
    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize skill library.
        
        :param cache_dir: Directory to cache skills (default: galaxy/planning/skills/cache)
        """
        if cache_dir is None:
            cache_dir = Path(__file__).parent / "cache"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # In-memory skill storage
        self.skills: Dict[str, Skill] = {}
        
        # Indexes for fast lookup
        self.skills_by_type: Dict[SkillType, List[str]] = {
            SkillType.EXECUTION: [],
            SkillType.CORE: [],
            SkillType.META: []
        }
        self.skills_by_application: Dict[str, List[str]] = {}  # UFO²: application -> skill IDs
        self.skills_by_capability: Dict[str, List[str]] = {}  # UFO³: capability -> skill IDs
        
        # Load cached skills
        self._load_cached_skills()
    
    def _load_cached_skills(self) -> None:
        """Load previously saved skills from cache"""
        try:
            cache_file = self.cache_dir / "skills.json"
            if cache_file.exists():
                with open(cache_file, 'r') as f:
                    skills_data = json.load(f)
                
                for skill_data in skills_data:
                    try:
                        skill = Skill.from_dict(skill_data)
                        self.add_skill(skill, save=False)
                    except Exception as e:
                        self.logger.warning(f"Failed to load skill {skill_data.get('skill_id')}: {e}")
                
                self.logger.info(f"Loaded {len(self.skills)} skills from cache")
        except Exception as e:
            self.logger.warning(f"Could not load cached skills: {e}")
    
    def _save_cached_skills(self) -> None:
        """Save skills to cache"""
        try:
            cache_file = self.cache_dir / "skills.json"
            skills_data = [skill.to_dict() for skill in self.skills.values()]
            
            with open(cache_file, 'w') as f:
                json.dump(skills_data, f, indent=2)
            
            self.logger.info(f"Saved {len(self.skills)} skills to cache")
        except Exception as e:
            self.logger.warning(f"Could not save cached skills: {e}")
    
    def add_skill(self, skill: Skill, save: bool = True) -> None:
        """
        Add skill to library.
        
        :param skill: Skill to add
        :param save: Whether to save to cache immediately
        """
        self.skills[skill.skill_id] = skill
        
        # Update indexes
        self.skills_by_type[skill.skill_type].append(skill.skill_id)
        
        if skill.application:
            if skill.application not in self.skills_by_application:
                self.skills_by_application[skill.application] = []
            self.skills_by_application[skill.application].append(skill.skill_id)
        
        for capability in skill.device_capabilities:
            if capability not in self.skills_by_capability:
                self.skills_by_capability[capability] = []
            self.skills_by_capability[capability].append(skill.skill_id)
        
        if save:
            self._save_cached_skills()
    
    def get_skill(self, skill_id: str) -> Optional[Skill]:
        """Get skill by ID"""
        return self.skills.get(skill_id)
    
    def find_skills(
        self,
        skill_type: Optional[SkillType] = None,
        application: Optional[str] = None,
        required_capabilities: Optional[List[str]] = None,
        min_success_rate: float = 0.0,
        limit: Optional[int] = None
    ) -> List[Skill]:
        """
        Find skills matching criteria.
        
        :param skill_type: Filter by skill type
        :param application: Filter by application (UFO²)
        :param required_capabilities: Filter by required capabilities (UFO³)
        :param min_success_rate: Minimum success rate
        :param limit: Maximum number of results
        :return: List of matching skills, sorted by success rate
        """
        candidate_ids: Set[str] = set()
        
        # Start with all skills or filter by type
        if skill_type:
            candidate_ids = set(self.skills_by_type[skill_type])
        else:
            candidate_ids = set(self.skills.keys())
        
        # Filter by application
        if application:
            app_skills = set(self.skills_by_application.get(application, []))
            candidate_ids &= app_skills
        
        # Filter by capabilities
        if required_capabilities:
            capability_skills = set()
            for cap in required_capabilities:
                capability_skills.update(self.skills_by_capability.get(cap, []))
            candidate_ids &= capability_skills
        
        # Get skills and filter by success rate
        matching_skills = [
            self.skills[skill_id]
            for skill_id in candidate_ids
            if self.skills[skill_id].success_rate >= min_success_rate
        ]
        
        # Sort by success rate (descending), then by usage count
        matching_skills.sort(
            key=lambda s: (s.success_rate, s.usage_count),
            reverse=True
        )
        
        if limit:
            matching_skills = matching_skills[:limit]
        
        return matching_skills
    
    def get_composition(self, meta_skill_id: str) -> List[Skill]:
        """
        Get skills that compose a meta skill.
        
        :param meta_skill_id: Meta skill ID
        :return: List of component skills
        """
        meta_skill = self.get_skill(meta_skill_id)
        if not meta_skill or meta_skill.skill_type != SkillType.META:
            return []
        
        component_skills = []
        for component_id in meta_skill.composed_of:
            component = self.get_skill(component_id)
            if component:
                component_skills.append(component)
        
        return component_skills
    
    def record_skill_usage(self, skill_id: str, success: bool) -> None:
        """
        Record skill usage and update statistics.
        
        :param skill_id: Skill ID
        :param success: Whether skill execution succeeded
        """
        skill = self.get_skill(skill_id)
        if skill:
            skill.record_usage(success)
            self._save_cached_skills()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get library statistics"""
        return {
            "total_skills": len(self.skills),
            "execution_skills": len(self.skills_by_type[SkillType.EXECUTION]),
            "core_skills": len(self.skills_by_type[SkillType.CORE]),
            "meta_skills": len(self.skills_by_type[SkillType.META]),
            "applications": len(self.skills_by_application),
            "capabilities": len(self.skills_by_capability),
            "average_success_rate": (
                sum(s.success_rate for s in self.skills.values()) / len(self.skills)
                if self.skills else 0.0
            )
        }


"""Reusable teaching skills and their registry."""

from probe.skills.base import Skill, SkillContext, SkillRegistry
from probe.skills.exercise import GenerateExercise
from probe.skills.explanation import ExplainConcept
from probe.skills.follow_up import AskFollowUp
from probe.skills.grading import GradeAnswer
from probe.skills.report import WriteReport

__all__ = ["Skill", "SkillContext", "SkillRegistry", "build_skills"]


def build_skills(context: SkillContext) -> SkillRegistry:
    skills = [GradeAnswer(), AskFollowUp(), ExplainConcept(), GenerateExercise(), WriteReport()]
    return SkillRegistry(skills, context)

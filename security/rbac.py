"""
Simplified Role-Based Access Control (RBAC).

Roles        : ADMIN, OPERATOR, AUDITOR
Permissions  : ENROLL, IDENTIFY, VIEW_LOGS, DELETE_SUBJECT, LIST_SUBJECTS
"""

from enum import Enum


class Role(str, Enum):
    ADMIN    = 'ADMIN'
    OPERATOR = 'OPERATOR'
    AUDITOR  = 'AUDITOR'


class Permission(str, Enum):
    ENROLL         = 'ENROLL'
    IDENTIFY       = 'IDENTIFY'
    VIEW_LOGS      = 'VIEW_LOGS'
    DELETE_SUBJECT = 'DELETE_SUBJECT'
    LIST_SUBJECTS  = 'LIST_SUBJECTS'


ROLE_PERMISSIONS: dict[Role, set[Permission]] = {
    Role.ADMIN:    set(Permission),                                     # all
    Role.OPERATOR: {Permission.ENROLL, Permission.IDENTIFY},
    Role.AUDITOR:  {Permission.VIEW_LOGS, Permission.LIST_SUBJECTS},
}


def check_permission(role: str, permission: Permission) -> bool:
    """Return True if *role* has *permission*, False otherwise."""
    try:
        r = Role(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS.get(r, set())

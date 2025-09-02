from pydantic import BaseModel, EmailStr, constr
from typing import Literal

class UserCreate(BaseModel):
    email: EmailStr
    password: constr(min_length=6)
    confirm_password: constr(min_length=6)
    role: str

class ResetPassword(BaseModel):
    email: EmailStr
    new_password: constr(min_length=6)

class ChangePassword(BaseModel):
    email: EmailStr
    password: constr(min_length=6)
    new_password: constr(min_length=6)

class Login(BaseModel):
    email: EmailStr
    password: constr(min_length=6)
    role: Literal["admin", "member"]


class DeleteMemberRequest(BaseModel):
    email: str
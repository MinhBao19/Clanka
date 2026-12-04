import asyncio
import json
import os
from typing import Literal
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from .serialization import to_jsonable

class Registration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1,max_length=128)
    robot: str = Field(min_length=1,max_length=128)
    timeout: FiniteFloat = Field(default=2,ge=.2,le=30)

class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1,max_length=128)
    sequence: int = Field(strict=True,ge=0,le=2**53-1)
    operation: Literal["joints","actuators","hold","heartbeat","state","step"]
    values: dict[str,FiniteFloat] | None = Field(default=None,max_length=256)
    steps: int = Field(default=1,strict=True,ge=1,le=10000)

def execute(manager, command):
    return to_jsonable(manager.dispatch(**command.model_dump()))

def router(manager):
    r = APIRouter()
    @r.post("/api/v1/controllers/register")
    def register(body: Registration):
        return manager.register(**body.model_dump())
    @r.get("/api/v1/controllers")
    def listing():
        return manager.list()
    @r.post("/api/v1/controllers/command")
    def command(body: Command):
        return execute(manager,body)
    @r.post("/api/v1/controllers/release")
    def release(body: Command):
        manager.release(body.token)
        return {"accepted": True}
    @r.post("/api/v1/controllers/revoke/{robot}")
    def revoke(robot: str):
        manager.revoke(robot)
        return {"accepted": True}
    @r.websocket("/ws/v1/controllers")
    async def ws(socket: WebSocket):
        await socket.accept()
        try:
            while True:
                raw = await socket.receive_text()
                try:
                    result = await asyncio.to_thread(execute,manager,Command.model_validate_json(raw))
                except Exception as exc:
                    result = {"accepted":False,"error":str(exc)}
                await socket.send_json(result)
        except WebSocketDisconnect:
            pass
    return r

class UDP(asyncio.DatagramProtocol):
    def __init__(self,manager):
        self.manager=manager
        self.pending=0
    def connection_made(self,transport):
        self.transport=transport
    def datagram_received(self,data,addr):
        if len(data)>8192 or self.pending>=32:
            return
        self.pending+=1
        asyncio.create_task(self.handle(data,addr))
    async def handle(self,data,addr):
        try:
            cmd=Command.model_validate_json(data)
            if cmd.operation=="step":
                raise ValueError("UDP lockstep unsupported")
            result=await asyncio.to_thread(execute,self.manager,cmd)
            self.transport.sendto(json.dumps(result,allow_nan=False).encode(),addr)
        except Exception:
            pass
        finally:
            self.pending-=1

async def watchdog(manager):
    while True:
        await asyncio.to_thread(manager.expire)
        await asyncio.sleep(.05)

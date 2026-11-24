"""PyBullet adapter reusing the velocity-to-rotor controller (evaluation only).

Headless port of the old adapter: dynamics and collision geometry are unchanged. The
visual shapes of the old replay viewer are not ported.
"""
from __future__ import annotations

import numpy as np
import pybullet as p

from sim.physics.flight import DT, GRAVITY, INERTIA, MASS, MIX, TICKS, Flight


class BulletFlight(Flight):
    """Rigid-body backend; call `close()` when done.

    `contact[m]` is True if any body of mission m touched anything during the last step.
    """

    def __init__(self, starts: np.ndarray) -> None:
        super().__init__(starts)
        self.client = p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not connect to PyBullet")
        self.contact = np.zeros(len(self.pos), dtype=bool)
        self.offsets = np.zeros_like(self.pos)
        # Missions share one physics world and are kept apart along x.
        self.offsets[..., 0] = np.arange(len(self.pos))[:, None] * 120
        self.bodies: dict = {}
        self.rotations = np.broadcast_to(np.eye(3), (*self.pos.shape[:-1], 3, 3)).copy()
        try:
            self._spawn()
        except Exception:
            self.close()
            raise

    def _spawn(self) -> None:
        client = self.client
        p.setTimeStep(DT, physicsClientId=client)
        p.setGravity(0, 0, -GRAVITY, physicsClientId=client)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, physicsClientId=client)
        plane = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=client)
        p.createMultiBody(0, plane, physicsClientId=client)
        airframe = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.24, height=0.095,
                                          physicsClientId=client)
        for index in np.ndindex(self.pos.shape[:-1]):
            body = p.createMultiBody(MASS, airframe, -1, self.pos[index] + self.offsets[index],
                                     physicsClientId=client)
            p.changeDynamics(body, -1, localInertiaDiagonal=INERTIA.tolist(),
                             linearDamping=0, angularDamping=0, physicsClientId=client)
            self.bodies[index] = body
        self.world_for_body = {body: index[0] for index, body in self.bodies.items()}

    def advance(self, horizontal: np.ndarray, altitude: float = 4.0) -> None:
        """Integrate one environment step in Bullet and read the states back."""
        self.contact.fill(False)
        client = self.client
        for _ in range(TICKS):
            self.update_motors(horizontal, altitude)
            wrench = self.motors @ MIX.T
            for index, body in self.bodies.items():
                rotation = self.rotations[index]
                force = wrench[index][0] * rotation[:, 2] - MASS * 0.16 * self.vel[index]
                p.applyExternalForce(body, -1, force, self.pos[index] + self.offsets[index],
                                     p.WORLD_FRAME, physicsClientId=client)
                p.applyExternalTorque(body, -1, wrench[index][1:], p.LINK_FRAME,
                                      physicsClientId=client)
            p.stepSimulation(physicsClientId=client)
            for index, body in self.bodies.items():
                position, quaternion = p.getBasePositionAndOrientation(
                    body, physicsClientId=client)
                linear, angular = p.getBaseVelocity(body, physicsClientId=client)
                rotation = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
                self.rotations[index] = rotation
                self.pos[index] = position - self.offsets[index]
                self.angles[index] = p.getEulerFromQuaternion(quaternion)
                self.vel[index] = linear
                self.rates[index] = rotation.T @ angular
            for point in p.getContactPoints(physicsClientId=client):
                for body in point[1:3]:
                    if body in self.world_for_body:
                        self.contact[self.world_for_body[body]] = True

    def close(self) -> None:
        """Disconnect the physics client (idempotent)."""
        if self.client >= 0:
            p.disconnect(physicsClientId=self.client)
            self.client = -1

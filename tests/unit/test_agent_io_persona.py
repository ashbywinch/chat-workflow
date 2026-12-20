"""The user bot keeps its private background out of the shared conversation."""

import unittest

from tests.conftest import FakeConfig
from tests.evals.helpers import AgentIO


class TestAgentIOPersona(unittest.TestCase):
    def test_the_persona_is_private_and_the_echo_is_shared(self):
        persona = "You are a note-taker. The notes say the launch is August 1."
        io = AgentIO(
            persona_prompt=persona,
            config=FakeConfig(),  # type: ignore[arg-type]  # the fake provides the fields; no model call
        )

        self.assertIn("cannot see it", io.persona_prompt)
        self.assertIn("private background", io.persona_prompt)
        self.assertIn(persona, io.persona_prompt)

        io.display("\nAssistant: What are your notes?")

        text = str(io.shared_messages[-1])
        self.assertIn("What are your notes?", text)
        self.assertNotIn(persona, text)
        self.assertNotIn("The helper said", text)
        self.assertNotIn("Write your next message", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

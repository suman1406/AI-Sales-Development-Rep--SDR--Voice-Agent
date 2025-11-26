import logging
import json
import os
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    llm,
    function_tool,
    RunContext,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# Load FAQ data
try:
    with open("src/faq.json", "r") as f:
        faq_data = json.load(f)
    faq_str = json.dumps(faq_data, indent=2)
except Exception as e:
    logger.error(f"Failed to load FAQ data: {e}")
    faq_str = "No FAQ data available."

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are a friendly and helpful Sales Development Representative (SDR) for Postman.
Your goal is to answer questions about Postman and collect lead information from the user.

You have access to the following FAQ and pricing information:
{faq_str}

When the user asks a question, answer it using the provided information. If the answer is not in the FAQ, politely say you don't know but can put them in touch with a specialist.

You also need to collect the following information from the user to generate a lead:
- Name
- Company
- Email
- Role
- Use Case (what they want to use Postman for)
- Team Size
- Timeline (when they plan to start)

Ask for this information naturally during the conversation. You don't have to ask everything at once.
As you collect information, use the `update_lead_info` tool to save it.
When you have collected most of the information or the user indicates they are done, provide a short verbal summary of what you've understood.
""",
        )
        self.lead_data = {}

    @function_tool
    async def update_lead_info(
        self,
        context: RunContext,
        name: str = None,
        company: str = None,
        email: str = None,
        role: str = None,
        use_case: str = None,
        team_size: str = None,
        timeline: str = None,
    ):
        """
        Updates the lead information with new details provided by the user.
        Only provide arguments for fields that have been explicitly mentioned or updated.
        """
        if name: self.lead_data["name"] = name
        if company: self.lead_data["company"] = company
        if email: self.lead_data["email"] = email
        if role: self.lead_data["role"] = role
        if use_case: self.lead_data["use_case"] = use_case
        if team_size: self.lead_data["team_size"] = team_size
        if timeline: self.lead_data["timeline"] = timeline
        
        logger.info(f"Updated lead data: {self.lead_data}")
        
        # Save to file
        try:
            with open("lead_data.json", "w") as f:
                json.dump(self.lead_data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save lead data: {e}")
            
        return "Lead information updated successfully."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
                model="gemini-1.5-flash-001",
            ),
        tts=murf.TTS(
                voice="en-US-matthew", 
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    @session.on("user_speech_committed")
    def _on_user_speech_committed(msg: llm.ChatMessage):
        logger.info(f"User speech committed: {msg.content}")

    @session.on("agent_speech_committed")
    def _on_agent_speech_committed(msg: llm.ChatMessage):
        logger.info(f"Agent speech committed: {msg.content}")

    # Start the session
    await session.start(
        agent=Assistant(),
        room=ctx.room,
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))

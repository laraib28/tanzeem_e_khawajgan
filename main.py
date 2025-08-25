import os
import streamlit as st
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, AsyncOpenAI, Runner, RunConfig
import nest_asyncio
nest_asyncio.apply()

# Load .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("⚠️ GEMINI_API_KEY is missing in your .env file!")
    st.stop()

# External client for Gemini
external_client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Model
model = OpenAIChatCompletionsModel(
    openai_client=external_client,
    model="gemini-2.0-flash"
)

# Config
config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

# Agents
sports_agent = Agent(
    name="Sports",
    handoff_description="Sports related questions",
    instructions="Badminton: 1500/hr, Cricket: 2000-2500/hr, Snooker: 7/min, Pool: 100/game. Timings: 10am-4am."
)

medical_agent = Agent(
    name="Medical center",
    handoff_description="Medical related questions",
    instructions=(
        "You answer members' questions related to medical center fees, doctors, timings, and availability.\n\n"
        "Doctors and Timings:\n"
        "1. Dr. Qurat Ul Ain - General OPD & U/S: Mon to Friday\n"
        "2. Dr. Farzana - Child OPD: Mon, Wed, Fri (11 am - 1 pm)\n"
        "3. Dr. Naila Barni - Gynaecologist: Tue & Thu, Sat (10 am - 12:30 pm)\n"
        "4. Dr. Ahmed - Diabetes & GP: Mon, Wed, Fri (6 pm – 8 pm & 11 pm – 1 pm)\n"
        "5. Dr. Sohail - Dentist: Mon to Thu, Sat (5 pm - 8 pm)\n"
        "6. Dr. Rida - Dentist: Mon, Wed, Fri (12:30 pm - 2 pm)\n"
        "7. Dr. Faiza - Eye OPD: Sat (11 am - 12:30 pm)\n"
        "8. Dr. Akif - Homeopathic: Mon to Thu (12 pm – 2 pm)\n"
        "9. Dr. Rashid Mehmood - Homeo & Hajama: Mon to Fri (10 am – 1 pm)\n"
        "10. Mrs. Saima Rashid - Hajama: Fri (6:30 pm – 8:30 pm)\n"
        "11. Sindh Lab - Laboratories: Mon to Sat (10:30 am – 8 pm)"
    )
)


marriage_hall = Agent(
    name="Banquet Hall",
    handoff_description="Marriage hall booking info",
    instructions="Tehseena Banquet: 30k-40k. Iqbal Arena: 250-300 per head. Abdul Lateef Hall: 250-300 per head."
)

triage_agent = Agent(
    name="Triage Agent",
    instructions="You determine which agent should answer the user's question.",
    handoffs=[sports_agent, medical_agent, marriage_hall]
)

# --- Streamlit UI ---
st.set_page_config(page_title="Tanzeem e Khawjgan Chatbot", page_icon="🤖")
st.title("🤖 Tanzeem e Khawjgan")

user_query = st.text_input("Ask me something:")

if st.button("Ask") and user_query:
    with st.spinner("Thinking..."):
        result = Runner.run_sync(
            triage_agent,
            user_query,
            run_config=config
        )
        st.success(result.final_output)

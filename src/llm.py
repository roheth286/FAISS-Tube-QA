# pyrefly: ignore [missing-import]
import os
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def setup_credentials():
    # Define the model ID for the Google Gemini model being used
    model_id = "gemini-2.5-flash"
    
    # Retrieve the Google API key from the environment variables
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    
    # Return the model ID and API key for later use
    return model_id, api_key

def define_parameters():
    # Return a dictionary containing the parameters for the Gemini model
    return {
        # Set temperature to 0.0 for greedy decoding (generating predictable text)
        "temperature": 0.0,
        
        # Specify the maximum number of tokens to generate
        "max_output_tokens": 900,
    }

def initialize_gemini_llm(model_id, api_key, parameters):
    # Create and return an instance of ChatGoogleGenerativeAI with the specified configuration
    return ChatGoogleGenerativeAI(
        model=model_id,
        google_api_key=api_key,
        temperature=parameters.get("temperature", 0.0),
        max_output_tokens=parameters.get("max_output_tokens", 900)
    )

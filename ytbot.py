# pyrefly: ignore [missing-import]
import gradio as gr
import re  
import os
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from youtube_transcript_api import YouTubeTranscriptApi 
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore [missing-import]
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings 
# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import FAISS  
# pyrefly: ignore [missing-import]
from langchain_classic.chains import LLMChain  
from langchain_core.prompts import PromptTemplate  
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings

def get_video_id(url):
    pattern = r'https:\/\/www\.youtube\.com\/watch\?v=([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    else:
        return None

def get_transcript(url):

    video_id = get_video_id(url)

    api = YouTubeTranscriptApi()

    transcripts = api.list(video_id)

    transcript = None

    for t in transcripts:

        if t.language_code != "en":
            continue

        if not t.is_generated:
            return t.fetch()

        if transcript is None:
            transcript = t.fetch()

    return transcript


def process(transcript):
    txt = ""
    for i in transcript:
        try:
            txt += f"Text: {i.text} Start: {i.start}\n"
        except KeyError:
            pass
       
    return txt

def chunk_transcript(formatted_transcript,chunk_size=200,chunk_overlap=20):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    chunks=text_splitter.split_text(formatted_transcript)
    return chunks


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


def setup_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def create_faiss_index(chunks, embedding_model):
    return FAISS.from_texts(chunks, embedding_model)

def perform_similarity_search(faiss_index, query, k=3):
    results = faiss_index.similarity_search(query, k=k)
    return results

def create_summary_prompt():
    template = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are an AI assistant tasked with summarizing YouTube video transcripts. Provide concise, informative summaries that capture the main points of the video content.

    Instructions:
    1. Summarize the transcript in a single concise paragraph.
    2. Ignore any timestamps in your summary.
    3. Focus on the spoken content (Text) of the video.

    Note: In the transcript, "Text" refers to the spoken words in the video, and "start" indicates the timestamp when that part begins in the video.<|eot_id|><|start_header_id|>user<|end_header_id|>
    Please summarize the following YouTube video transcript:

    {transcript}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    
    # Create the PromptTemplate object with the defined template
    prompt = PromptTemplate(
        input_variables=["transcript"],
        template=template
    )
    
    return prompt

def create_summary_chain(llm, prompt):
    return prompt | llm

def retrieve(query, faiss_index, k=7):
    relevant_context = faiss_index.similarity_search(query, k=k)
    return relevant_context

def create_qa_prompt_template():
    qa_template = """
    You are an expert assistant providing detailed answers based on the following video content.

    Relevant Video Context: {context}

    Based on the above context, please answer the following question:
    Question: {question}
    """

    # Create the PromptTemplate object
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=qa_template
    )

    return prompt_template

def create_qa_chain(llm, prompt_template):
    return prompt_template | llm 

def generate_answer(question, faiss_index, qa_chain, k=7):
    relevant_context = retrieve(question, faiss_index, k=k)
    answer = qa_chain.invoke({"context": relevant_context, "question": question})
    return answer

# Initialize variables to store the transcript after fetching and preprocessing
fetched_transcript = None
processed_transcript = ""

def summarize_video(video_url):
    global fetched_transcript, processed_transcript
    if video_url:
        fetched_transcript = get_transcript(video_url)
        processed_transcript = process(fetched_transcript)
    else:
        return "Please provide a valid YouTube URL."
    if processed_transcript:
        model_id, api_key = setup_credentials()
        llm = initialize_gemini_llm(
            model_id,
            api_key,
            define_parameters()
        )
        summary_prompt = create_summary_prompt()
        summary_chain = create_summary_chain(
            llm,
            summary_prompt
        )
        response = summary_chain.invoke(
            {"transcript": processed_transcript}
        )
        summary = (
            response.content
            if hasattr(response, "content")
            else response
        )
        return summary
    else:
        return "No transcript available. Please fetch the transcript first."

def answer_question(video_url, user_question):
    global fetched_transcript, processed_transcript
    if not processed_transcript:
        if video_url:
            fetched_transcript = get_transcript(video_url)
            processed_transcript = process(fetched_transcript)
        else:
            return "Please provide a valid YouTube URL."

    if processed_transcript and user_question:
        chunks = chunk_transcript(processed_transcript)
        model_id, api_key = setup_credentials()
        llm = initialize_gemini_llm(model_id, api_key, define_parameters())
        embedding_model = setup_embedding_model()
        faiss_index = create_faiss_index(chunks, embedding_model)
        qa_prompt = create_qa_prompt_template()
        qa_chain = create_qa_chain(llm, qa_prompt)
        answer = generate_answer(user_question, faiss_index, qa_chain)
        answer_text = (
            answer.content
            if hasattr(answer, "content")
            else answer
        )
        return answer_text
    else:
        return "Please provide a valid question and ensure the transcript has been fetched."

with gr.Blocks() as interface:
    video_url = gr.Textbox(label="YouTube Video URL", placeholder="Enter the YouTube Video URL")
    summary_output = gr.Textbox(label="Video Summary", lines=5)
    question_input = gr.Textbox(label="Ask a Question About the Video", placeholder="Ask your question")
    answer_output = gr.Textbox(label="Answer to Your Question", lines=5)
    summarize_btn = gr.Button("Summarize Video")
    question_btn = gr.Button("Ask a Question")
    transcript_status = gr.Textbox(label="Transcript Status", interactive=False)
    summarize_btn.click(summarize_video, inputs=video_url, outputs=summary_output)
    question_btn.click(answer_question, inputs=[video_url, question_input], outputs=answer_output)
interface.launch(server_name="127.0.0.1", server_port=7860)


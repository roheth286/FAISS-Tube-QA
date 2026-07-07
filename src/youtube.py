# pyrefly: ignore [missing-import]
import re
# pyrefly: ignore [missing-import]
from youtube_transcript_api import YouTubeTranscriptApi
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

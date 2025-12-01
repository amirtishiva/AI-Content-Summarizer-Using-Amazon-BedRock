import streamlit as st
import boto3
import json


def get_summary(text):
    
    bedrock = boto3.client(service_name='bedrock-runtime', region_name='us-east-1')
    
    
    payload = {
        "inputText": f"Summarize the following text in a professional tone:\n\n{text}",
        "textGenerationConfig": {
            "maxTokenCount": 512,
            "temperature": 0.5,
            "topP": 0.9
        }
    }
   
    response = bedrock.invoke_model(
        body=json.dumps(payload),
        modelId="amazon.titan-text-express-v1",
        contentType="application/json",
        accept="application/json"
    )
    
    
    response_body = json.loads(response.get('body').read())
    return response_body.get('results')[0].get('outputText')


st.set_page_config(page_title="AI Summarizer", page_icon="🤖")

st.title("🤖 AI Content Summarizer")
st.write("Powered by **Amazon Bedrock** & **Titan Express**")


user_input = st.text_area("Paste your article here:", height=200)


if st.button("Generate Summary"):
    if not user_input:
        st.warning("Please paste some text first!")
    else:
        with st.spinner("Asking the AI..."):
            try:
                
                summary_result = get_summary(user_input)
                
                
                st.success("Summary Generated!")
                st.markdown("### Result:")
                st.write(summary_result)
            except Exception as e:
                st.error(f"Error: {e}")
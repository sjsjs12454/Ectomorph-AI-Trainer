from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from prompts import PARSER_PROMPT, PLANNER_PROMPT

app = FastAPI(title="Ectomorph AI Trainer API")

# 允许前端跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保你本地已经启动了 Ollama 并 pull 了相应的模型 (如 llama3)
llm = Ollama(model="llama3")

class TrainingLog(BaseModel):
    user_input: str
    next_session_day: int # 1 到 4，代表每周的第几次训练

@app.post("/api/analyze_and_plan")
async def analyze_and_plan(log: TrainingLog):
    # Agent 1: 数据解析
    parser_template = PromptTemplate(input_variables=["user_input"], template=PARSER_PROMPT)
    parsed_data = llm.invoke(parser_template.format(user_input=log.user_input))
    
    # Agent 2 & 3: 疲劳度评估与动态计划生成
    planner_template = PromptTemplate(input_variables=["parsed_data", "next_session_day"], template=PLANNER_PROMPT)
    final_plan = llm.invoke(planner_template.format(
        parsed_data=parsed_data, 
        next_session_day=log.next_session_day
    ))
    
    return {
        "status": "success",
        "parsed_context": parsed_data,
        "next_plan": final_plan
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
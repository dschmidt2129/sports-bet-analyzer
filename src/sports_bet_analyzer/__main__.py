import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "sports_bet_analyzer.api:app",
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8000")),
    )
# todo: create a batch process that will load sports lines that runs on wednesdays and fridays

# todo: should add a process that takes bet hit history and factors that into the suggestions

# todo: need to test the security updates for player parlay changes

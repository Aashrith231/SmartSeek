import os
import random

os.makedirs("test_data", exist_ok=True)

topics = [
    "machine learning", "football", "cooking recipes",
    "space exploration", "music theory", "programming",
    "health and fitness", "travel", "history", "movies"
]

for i in range(50):
    topic = random.choice(topics)
    content = f"This file is about {topic}. " * random.randint(20, 50)
    
    with open(f"test_data/file_{i}.txt", "w", encoding="utf-8") as f:
        f.write(content)

print("Created 50 test files in 'test_data' folder")
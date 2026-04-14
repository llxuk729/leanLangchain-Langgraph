import json
import glob
import os

def update_langgraph_config():
    # 查找所有包含 graph 变量的 py 文件
    py_files = glob.glob("*.py")
    
    graphs = {}
    for file in py_files:
        if file in ["update_config.py", "main.py"]:  # 排除某些文件
            continue
        
        # 简单检查文件是否包含 "graph = " 
        try:
            with open(file, 'r', encoding='utf-8') as f:
                content = f.read()
                if "graph = " in content or "graph=builder.compile()" in content:
                    # 用文件名作为 key（去掉 .py 后缀）
                    key = file.replace(".py", "")
                    graphs[key] = f"./{file}:graph"
        except Exception as e:
            print(f"读取 {file} 失败: {e}")
    
    # 读取现有配置
    config_path = "langgraph.json"
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        config = {}
    
    # 更新 graphs 配置
    config["graphs"] = graphs
    config["env"] = ".env"
    config["dependencies"] = ["."]
    
    # 写入配置
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"已更新配置，发现 {len(graphs)} 个图:")
    for key in graphs:
        print(f"  - {key}")

if __name__ == "__main__":
    update_langgraph_config()
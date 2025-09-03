import time
from collections import deque
from pathlib import Path
import json, hashlib, csv, ast
from typing import List, Tuple

class RateLimiter:
    def __init__(self, max_requests_per_minute):
        self.max_rpm = max_requests_per_minute
        self.request_timestamps = deque()
        self.seconds_per_request = 60.0 / max_requests_per_minute if max_requests_per_minute > 0 else 0
    
    def wait_if_needed(self):
        """Wait if necessary to maintain the rate limit"""
        if self.max_rpm <= 0:  # No rate limiting if max_rpm is 0 or negative
            return
            
        current_time = time.time()
        
        # Remove timestamps older than 1 minute
        while self.request_timestamps and current_time - self.request_timestamps[0] > 60:
            self.request_timestamps.popleft()
        
        # If we've reached the limit, wait until we can make another request
        if len(self.request_timestamps) >= self.max_rpm:
            # Calculate sleep time based on oldest request
            sleep_time = 60 - (current_time - self.request_timestamps[0])
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        # Add current timestamp after potentially waiting
        self.request_timestamps.append(time.time())


def msg_id(msg):  # stable hash for de-dup/resume
    return hashlib.sha256(json.dumps(msg, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def write_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def load_done_ids(path):
    if not Path(path).exists(): return set()
    done = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done

def load_markers(file_path):
    with open(file_path, 'r') as f:
        d = json.load(f)
    return d.get("markers", None)

def mkdir_p(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def load_csv(file_path, load_gt=False):
    """
    Reading a csv file. Mostly used for reading external datasets that comes as csv
    """
    # read the messages column of the csv file
    def is_list_literal_string(s):
        return isinstance(s, str) and s.strip().startswith("[") and s.strip().endswith("]")

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        messages = [row['messages'] for row in reader]

        if load_gt: # attempt to load ground truth from dataset
            ground_truth = int([row['scam'] for row in reader])
            return messages, ground_truth

        if is_list_literal_string(messages[0]): # parse messages from string to list
            if load_gt:
                return [ast.literal_eval(msg) for msg in messages]
            return [ast.literal_eval(msg) for msg in messages]
        else:
            return messages

def load_jsonl(file_path, load_gt=False) -> List[Tuple]:
    """
    Reading a JSONL (JSON Lines) file. Each line in the file should be a valid JSON object.
    """
    ret = []
    with open(file_path, 'r') as f:
        for line in f:
            line_json = json.loads(line)
            if load_gt and "scam" in line_json and "messages" in line_json:
                ret.append((line_json["id"], line_json["messages"], int(line_json["scam"])))
            elif "messages" in line_json:
                ret.append((line_json["id"], line_json["messages"]))
    return ret

def title_case_remove_underscores(s):
    return s.replace('_', ' ').title()
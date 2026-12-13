#!/usr/bin/env python3
"""
Extract per-user conversation histories from SwipeStats raw JSONL.

For each user record, build one conversation entry per match:
- fields: user_id, partner_id, pair_id, match_id, messages
- messages is a list of message strings (truncated per message)

Filters:
- Drop conversations with total character length < min_convo_chars
- English gate: the first up-to-3 messages must all be detected as English
- Optional caps: max_input_rows (records), max_conversations (written convos)
"""

import argparse
import json
from pathlib import Path

from langdetect import detect, LangDetectException
from tqdm import tqdm


def _get_content(entry: dict, max_chars: int) -> str | None:
    """Fetch message content, respecting a per-entry character limit."""
    content = (
        entry.get('contentRaw')
        or entry.get('message')
        or entry.get('content')
        or entry.get('body')
    )
    if content is None or not isinstance(content, str):
        return None
    return content[:max_chars] if len(content) > max_chars else content


def _derive_partner_id(user_label: str | None, sender: str | None, receiver: str | None) -> str | None:
    """Identify partner id relative to the record's user label."""
    if sender is None and receiver is None:
        return None
    if user_label is None:
        return receiver or sender
    if sender == user_label and receiver is not None:
        return receiver
    if receiver == user_label and sender is not None:
        return sender
    return receiver or sender


def _build_pair(user_id: str | int | None, partner_id: str | int) -> str:
    """Create a stable pair id."""
    uid = str(user_id) if user_id is not None else "unknown"
    return f"{uid}__{partner_id}"


def is_english(text: str) -> bool:
    """Check if text is in English using langdetect."""
    try:
        return detect(text) == 'en'
    except LangDetectException:
        return False


def _build_conversations_for_record(
    record: dict,
    max_message_chars: int,
    min_convo_chars: int,
) -> list[dict]:
    """Build conversation histories for a single raw record."""
    user_id = record.get('userId') or record.get('user_id')
    user_label = 'You'  # In raw data, the record owner is labeled as "You"
    conversations = []
    
    messages_list = record.get('file', {}).get('Messages', [])
    for match in messages_list:
        convo_messages = []
        partner_id = None
        
        for msg in match.get('messages', []):
            content = _get_content(msg, max_message_chars)
            if not content:
                continue
            
            sender = msg.get('from')
            receiver = msg.get('to')
            if partner_id is None:
                partner_id = _derive_partner_id(user_label, sender, receiver)
            convo_messages.append(content)
        
        if not convo_messages or partner_id is None:
            continue
        total_len = sum(len(m) for m in convo_messages)
        if total_len < min_convo_chars:
            continue
        
        conversations.append({
            'user_id': user_id,
            'partner_id': str(partner_id),
            'pair_id': _build_pair(user_id, partner_id),
            'match_id': match.get('match_id'),
            'messages': convo_messages,
        })
    
    return conversations


def extract_conversations(
    input_path: Path,
    output_path: Path,
    max_message_chars: int = 2000,
    max_input_rows: int | None = None,
    min_convo_chars: int = 0,
    max_conversations: int | None = None,
) -> dict:
    """Stream conversation histories; skip short or non-English conversations."""
    stats = {
        'read_lines': 0,
        'malformed': 0,
        'written_conversations': 0,
        'skipped_non_english': 0,
        'skipped_empty': 0,
        'skipped_too_short': 0,
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with input_path.open('r', encoding='utf-8') as fin, output_path.open('w', encoding='utf-8') as fout:
        for line_no, line in enumerate(tqdm(fin, desc="Processing records"), start=1):
            if max_input_rows is not None and stats['read_lines'] >= max_input_rows:
                break
            if max_conversations is not None and stats['written_conversations'] >= max_conversations:
                break
            if not line.strip():
                continue
            
            stats['read_lines'] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats['malformed'] += 1
                continue
            
            conversations = _build_conversations_for_record(record, max_message_chars, min_convo_chars)
            if not conversations:
                stats['skipped_empty'] += 1
                continue
            
            for convo in conversations:
                if max_conversations is not None and stats['written_conversations'] >= max_conversations:
                    break
                msgs = convo['messages']
                if not msgs:
                    stats['skipped_empty'] += 1
                    continue
                
                sample_msgs = msgs[:3] if len(msgs) >= 3 else msgs
                if not all(is_english(m) for m in sample_msgs):
                    stats['skipped_non_english'] += 1
                    continue
                
                fout.write(json.dumps(convo, ensure_ascii=False) + '\n')
                stats['written_conversations'] += 1
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Extract per-user conversation histories from SwipeStats raw JSONL.'
    )
    parser.add_argument(
        '--input_path',
        type=str,
        default='data/real_world_data/swipestats_raw.jsonl',
        help='Path to input SwipeStats JSONL file'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='data/real_world_data/swipestats_extracted',
        help='Output directory path'
    )
    parser.add_argument(
        '--output_filename',
        type=str,
        default='swipestats_messages_convo.jsonl',
        help='Output filename'
    )
    parser.add_argument(
        '--max_message_chars',
        type=int,
        default=2000,
        help='Maximum characters to keep per message.'
    )
    parser.add_argument(
        '--max_input_rows',
        type=int,
        default=None,
        help='Optional cap on how many input records to read.'
    )
    parser.add_argument(
        '--min_convo_chars',
        type=int,
        default=0,
        help='Minimum total characters per conversation.'
    )
    parser.add_argument(
        '--max_conversations',
        type=int,
        default=None,
        help='Optional cap on number of conversations to write.'
    )
    
    args = parser.parse_args()
    
    input_file = Path(args.input_path)
    output_dir = Path(args.output_path)
    output_file = output_dir / args.output_filename
    
    print(f"\n🔍 Reading data from: {input_file}")
    print(f"🔧 Conversation extraction; message cap: {args.max_message_chars} chars")
    if args.max_input_rows is not None:
        print(f"🔧 Max input rows: {args.max_input_rows}")
    if args.max_conversations is not None:
        print(f"🔧 Max conversations: {args.max_conversations}")
    
    stats = extract_conversations(
        input_path=input_file,
        output_path=output_file,
        max_message_chars=args.max_message_chars,
        max_input_rows=args.max_input_rows,
        min_convo_chars=args.min_convo_chars,
        max_conversations=args.max_conversations,
    )
    
    print("\n✅ Conversation extraction complete")
    print(f"   - Read records:               {stats['read_lines']:,}")
    print(f"   - Malformed lines:            {stats['malformed']:,}")
    print(f"   - Written conversations:      {stats['written_conversations']:,}")
    print(f"   - Skipped (non-English 1st3): {stats['skipped_non_english']:,}")
    print(f"   - Skipped (empty):            {stats['skipped_empty']:,}")
    print(f"\n💾 Output saved to: {output_file}")


if __name__ == '__main__':
    main()

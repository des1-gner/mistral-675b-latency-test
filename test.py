import boto3
import time
import json
import statistics

# Configuration
REGION = "us-west-2"
MODEL_ID = "mistral.mistral-large-3-675b-instruct"
NUM_RUNS = 10
MAX_TOKENS = 500  # Keep output small so we're testing input latency

# Generate a large context payload of approximately 50k tokens
# Rough estimate: 1 token ~ 4 characters, so 50k tokens ~ 200k characters
def generate_large_context(target_tokens=50000):
    # A repeating passage to pad context - roughly 100 tokens per repetition
    passage = (
        "The Amazon Web Services cloud platform provides a broad set of global cloud-based products "
        "including compute, storage, databases, analytics, networking, mobile, developer tools, "
        "management tools, IoT, security, and enterprise applications. "
        "These services help organisations move faster, lower IT costs, and scale applications. "
        "AWS is trusted by millions of customers including the fastest-growing startups, largest "
        "enterprises, and leading government agencies to power their infrastructure. "
    )
    repetitions = target_tokens // 100
    large_text = passage * repetitions
    return large_text

def run_single_test(client, run_number, context_text):
    print(f"\n--- Run {run_number}/{NUM_RUNS} ---")

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "text": f"Below is a large document. Please summarise it in 2-3 sentences.\n\n{context_text}"
                }
            ]
        }
    ]

    inference_config = {
        "maxTokens": MAX_TOKENS
    }

    result = {
        "run": run_number,
        "success": False,
        "empty_response": False,
        "ttft_ms": None,
        "total_latency_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "output_text": "",
        "error": None
    }

    try:
        request_start = time.time()
        first_token_time = None
        output_text = ""
        input_tokens = None
        output_tokens = None

        response = client.converse_stream(
            modelId=MODEL_ID,
            messages=messages,
            inferenceConfig=inference_config
        )

        stream = response.get("stream")

        if not stream:
            result["error"] = "No stream object returned"
            print(f"  ERROR: No stream object returned")
            return result

        for event in stream:
            current_time = time.time()

            # Content delta - first token
            if "contentBlockDelta" in event:
                if first_token_time is None:
                    first_token_time = current_time
                    ttft = (first_token_time - request_start) * 1000
                    result["ttft_ms"] = round(ttft, 2)
                    print(f"  Time to first token: {ttft:.0f}ms")

                delta = event["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    output_text += delta["text"]

            # Usage metadata
            elif "metadata" in event:
                usage = event["metadata"].get("usage", {})
                if usage:
                    input_tokens = usage.get("inputTokens")
                    output_tokens = usage.get("outputTokens")

            # Stop reason
            elif "messageStop" in event:
                stop_reason = event["messageStop"].get("stopReason")
                print(f"  Stop reason: {stop_reason}")

        total_latency = (time.time() - request_start) * 1000
        result["total_latency_ms"] = round(total_latency, 2)
        result["input_tokens"] = input_tokens
        result["output_tokens"] = output_tokens
        result["output_text"] = output_text
        result["success"] = True
        result["empty_response"] = len(output_text.strip()) == 0

        print(f"  Total latency: {total_latency:.0f}ms")
        print(f"  Input tokens: {input_tokens}")
        print(f"  Output tokens: {output_tokens}")
        print(f"  Output text length: {len(output_text)} chars")
        print(f"  Empty response: {result['empty_response']}")
        print(f"  Preview: {output_text[:150].strip()}...")

    except Exception as e:
        total_latency = (time.time() - request_start) * 1000
        result["total_latency_ms"] = round(total_latency, 2)
        result["error"] = str(e)
        print(f"  ERROR: {e}")

    return result


def main():
    print("=" * 60)
    print(f"Bedrock Mistral Large 3 675B - Latency Test")
    print(f"Model: {MODEL_ID}")
    print(f"Region: {REGION}")
    print(f"Runs: {NUM_RUNS}")
    print(f"Max output tokens: {MAX_TOKENS}")
    print("=" * 60)

    client = boto3.client("bedrock-runtime", region_name=REGION)

    print("\nGenerating large context (~50k tokens)...")
    context_text = generate_large_context(target_tokens=50000)
    print(f"Context length: {len(context_text):,} characters (~{len(context_text)//4:,} tokens estimated)")

    results = []

    for i in range(1, NUM_RUNS + 1):
        result = run_single_test(client, i, context_text)
        results.append(result)
        # Small pause between requests
        if i < NUM_RUNS:
            time.sleep(2)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    empty = [r for r in results if r["empty_response"]]

    print(f"\nTotal runs:        {NUM_RUNS}")
    print(f"Successful:        {len(successful)}")
    print(f"Failed (error):    {len(failed)}")
    print(f"Empty responses:   {len(empty)}")

    if successful:
        ttfts = [r["ttft_ms"] for r in successful if r["ttft_ms"] is not None]
        latencies = [r["total_latency_ms"] for r in successful]
        output_tokens_list = [r["output_tokens"] for r in successful if r["output_tokens"] is not None]

        print(f"\nLatency (ms):")
        print(f"  Min:    {min(latencies):.0f}")
        print(f"  Max:    {max(latencies):.0f}")
        print(f"  Median: {statistics.median(latencies):.0f}")
        print(f"  Mean:   {statistics.mean(latencies):.0f}")

        if ttfts:
            print(f"\nTime to First Token (ms):")
            print(f"  Min:    {min(ttfts):.0f}")
            print(f"  Max:    {max(ttfts):.0f}")
            print(f"  Median: {statistics.median(ttfts):.0f}")
            print(f"  Mean:   {statistics.mean(ttfts):.0f}")

        if output_tokens_list:
            print(f"\nOutput tokens:")
            print(f"  Min:    {min(output_tokens_list)}")
            print(f"  Max:    {max(output_tokens_list)}")
            print(f"  Mean:   {statistics.mean(output_tokens_list):.0f}")

    if failed:
        print(f"\nErrors:")
        for r in failed:
            print(f"  Run {r['run']}: {r['error']}")

    if empty:
        print(f"\nEmpty response runs: {[r['run'] for r in empty]}")

    # Save full results to file
    output_file = "mistral_latency_test_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to: {output_file}")


if __name__ == "__main__":
    main()

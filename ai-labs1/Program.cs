using System.Net.Http.Json;
using System.Text.Json.Serialization;

var http = new HttpClient { BaseAddress = new Uri("http://localhost:11434"), Timeout = TimeSpan.FromMinutes(5) };

// ---------- 1. chat ----------
var chatRequest = new
{
    model = "llama3.2",
    stream = false, // one JSON response instead of a token stream
    messages = new object[]
    {
        new { role = "system", content = "You are a concise tutor. Answer in two sentences." },
        new { role = "user", content = "What is an embedding?" }
    }
};

using var chatResponse = await http.PostAsJsonAsync("/api/chat", chatRequest);
chatResponse.EnsureSuccessStatusCode();
var chat = await chatResponse.Content.ReadFromJsonAsync<ChatResponse>();
Console.WriteLine($"Model says: {chat!.Message.Content}\n");


// ---------- 2. embeddings + cosine similarity ----------
string[] passages =
[
    "A Kubernetes Service exposes a set of pods on a stable virtual IP.",
    "kube-proxy programs iptables rules so traffic reaches the right pod.",
    "Mix flour, sugar and ripe bananas, then bake for 50 minutes.",
    "Persistent volumes keep data when a pod is rescheduled.",
];
const string query = "How does traffic get to my pods?";

async Task<float[]> EmbedAsync(string text)
{
    using var response = await http.PostAsJsonAsync("/api/embeddings", new { model = "nomic-embed-text", prompt = text });
    response.EnsureSuccessStatusCode();
    var body = await response.Content.ReadFromJsonAsync<EmbeddingResponse>();
    return body!.Embedding;
}

static double Cosine(float[] a, float[] b)
{
    double dot = 0, na = 0, nb = 0;
    for (var i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
}

var queryVector = await EmbedAsync(query);
Console.WriteLine($"Query vector has {queryVector.Length} dimensions\n");

var ranked = new List<(string Text, double Score)>();
foreach (var passage in passages)
    ranked.Add((passage, Cosine(queryVector, await EmbedAsync(passage))));

foreach (var (text, score) in ranked.OrderByDescending(r => r.Score))
    Console.WriteLine($"{score:F3}  {text}");




// ---------- DTOs for the parts of the response we read ----------
record ChatResponse([property: JsonPropertyName("message")] ChatMessage Message);
record ChatMessage([property: JsonPropertyName("content")] string Content);

record EmbeddingResponse([property: JsonPropertyName("embedding")] float[] Embedding);
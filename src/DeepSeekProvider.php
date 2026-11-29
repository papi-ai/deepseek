<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

namespace PapiAI\DeepSeek;

use Generator;
use PapiAI\Core\Contracts\NamedToolSelectableInterface;
use PapiAI\Core\Contracts\ProviderInterface;
use PapiAI\Core\Effort;
use PapiAI\Core\Exception\AuthenticationException;
use PapiAI\Core\Exception\ProviderException;
use PapiAI\Core\Exception\RateLimitException;
use PapiAI\Core\Exception\UnknownEffortException;
use PapiAI\Core\Http\Timeouts;
use PapiAI\Core\Message;
use PapiAI\Core\Response;
use PapiAI\Core\Role;
use PapiAI\Core\Schema\WireSchema;
use PapiAI\Core\StreamChunk;
use PapiAI\Core\ToolCall;
use PapiAI\Core\ToolChoice;
use RuntimeException;

/**
 * DeepSeek API provider for PapiAI.
 *
 * Bridges PapiAI's core types (Message, Response, ToolCall) with DeepSeek's OpenAI-compatible
 * API, handling format conversion in both directions. Supports chat completions, streaming,
 * tool calling, and structured JSON output.
 *
 * Authentication is via Bearer token in the Authorization header. All HTTP is done with ext-curl
 * directly, with no HTTP abstraction layer.
 *
 * Supported models:
 *   - deepseek-chat (general purpose)
 *   - deepseek-reasoner (reasoning)
 *
 * @see https://api-docs.deepseek.com/
 *
 * @psalm-import-type ChatOptions from ProviderInterface *
 * The neutral effort option maps to DeepSeek's nested thinking object. Thinking is on by
 * default here, so "none" disables it explicitly rather than omitting the field.
 */
class DeepSeekProvider implements ProviderInterface, NamedToolSelectableInterface
{
    private const API_URL = 'https://api.deepseek.com/chat/completions';

    /**
     * The name DeepSeek documents for the current Flash generation (V4.1-Flash at the time of
     * writing). Unlike the versioned names, it follows the generation forward.
     */
    public const MODEL_DEEPSEEK_FLASH = DeepSeekModel::Flash->value;
    /**
     * DeepSeek announced on 10 September 2026 that Pro requests would route to Flash from the 14th
     * until V4.1-Pro ships, then contradicted that on the pricing page. Treat as live but unstable.
     */
    public const MODEL_DEEPSEEK_V4_PRO = DeepSeekModel::V4Pro->value;

    /** @deprecated Retired 10 September 2026; routed to Flash "temporarily". Use MODEL_DEEPSEEK_FLASH. */
    public const MODEL_DEEPSEEK_V4_FLASH = DeepSeekModel::V4Flash->value;
    /** @deprecated Discontinued 24 July 2026; requests fail. Use MODEL_DEEPSEEK_FLASH. */
    public const MODEL_DEEPSEEK_CHAT = DeepSeekModel::Chat->value;
    /** @deprecated Discontinued 24 July 2026; requests fail. Use MODEL_DEEPSEEK_FLASH. */
    public const MODEL_DEEPSEEK_REASONER = DeepSeekModel::Reasoner->value;

    /**
     * Create a new DeepSeek provider instance.
     *
     * @param string $apiKey           DeepSeek API key for Bearer token authentication
     * @param string $defaultModel     Model to use when not specified in options
     * @param int    $defaultMaxTokens Maximum output tokens when not specified in options
     */
    /** @var array<string, string> reasoning_content keyed by the tool call ids it produced, for replay */
    private array $reasoning = [];

    public function __construct(
        private readonly string $apiKey,
        private readonly string $defaultModel = self::MODEL_DEEPSEEK_FLASH,
        private readonly int $defaultMaxTokens = 4096,
        private readonly ?Effort $defaultEffort = null,
        private readonly Timeouts $timeouts = new Timeouts(),
    ) {
    }

    /**
     * Send a chat completion request to the DeepSeek API.
     *
     * Converts PapiAI Messages to OpenAI-compatible format, sends the request,
     * and parses the response back into a core Response object.
     *
     * @param array<Message> $messages Conversation history as PapiAI Message objects
     * @param ChatOptions     $options  Request options (model, tools, maxTokens, temperature, toolChoice, etc.)
     *
     * @return Response Parsed response containing text, tool calls, usage, and stop reason
     *
     * @throws AuthenticationException When the API key is invalid (HTTP 401)
     * @throws RateLimitException      When rate limits are exceeded (HTTP 429)
     * @throws ProviderException       When the API returns any other error (HTTP 4xx/5xx)
     * @throws RuntimeException        When the cURL request itself fails
     */
    public function chat(array $messages, array $options = []): Response
    {
        $payload = $this->buildPayload($messages, $options);
        $response = $this->request($payload);

        $this->rememberReasoning($response['choices'][0]['message'] ?? []);

        return Response::fromOpenAI($response, $messages);
    }

    /**
     * Stream a chat completion from the DeepSeek API using server-sent events.
     *
     * Yields StreamChunk objects as partial responses arrive. The final chunk
     * has isComplete set to true.
     *
     * @param array<Message> $messages Conversation history as PapiAI Message objects
     *
     * @return iterable<StreamChunk> Stream of partial response chunks
     *
     * @throws RuntimeException When the cURL request itself fails
     */
    public function stream(array $messages, array $options = []): iterable
    {
        $payload = $this->buildPayload($messages, $options);
        $payload['stream'] = true;

        foreach ($this->streamRequest($payload) as $event) {
            $delta = $event['choices'][0]['delta'] ?? [];
            if (isset($delta['content'])) {
                yield new StreamChunk($delta['content']);
            }
            if (($event['choices'][0]['finish_reason'] ?? null) !== null) {
                yield new StreamChunk('', isComplete: true);
            }
        }
    }

    /**
     * Whether this provider supports tool calling.
     *
     * @return bool Always true; DeepSeek supports function calling
     */
    public function supportsTool(): bool
    {
        return true;
    }

    /**
     * Whether this provider supports vision (multimodal image input).
     *
     * @return bool Always false; DeepSeek does not support vision
     */
    public function supportsVision(): bool
    {
        return false;
    }

    /**
     * Whether this provider supports structured JSON output.
     *
     * @return bool Always false; DeepSeek guarantees valid JSON but cannot be given a schema
     */
    public function supportsStructuredOutput(): bool
    {
        return false;
    }

    /**
     * Get the provider identifier.
     *
     * @return string The provider name "deepseek"
     */
    public function getName(): string
    {
        return 'deepseek';
    }

    /**
     * Build the API request payload.
     */
    private function buildPayload(array $messages, array $options): array
    {
        $apiMessages = [];

        foreach ($messages as $message) {
            if ($message instanceof Message) {
                $apiMessages[] = $this->convertMessage($message);
            }
        }

        $payload = [
            'model' => $options['model'] ?? $this->defaultModel,
            'messages' => $apiMessages,
        ];

        if (isset($options['maxTokens'])) {
            $payload['max_tokens'] = $options['maxTokens'];
        }

        if (isset($options['temperature'])) {
            $this->assertSamplingAllowed($options);
            $payload['temperature'] = $options['temperature'];
        }

        if (isset($options['stopSequences'])) {
            $payload['stop'] = $options['stopSequences'];
        }

        // DeepSeek has a JSON mode but takes no schema; the agent states the schema in the prompt.
        if (isset($options['outputSchema'])) {
            $payload['response_format'] = ['type' => 'json_object'];
        }

        // Handle tools
        if (isset($options['tools']) && !empty($options['tools'])) {
            $payload['tools'] = $this->convertTools($options['tools']);
        }

        // Forced tool choice (OpenAI-compatible). Validation lives in core and throws before any HTTP call.
        if (isset($options['toolChoice'])) {
            $choice = ToolChoice::fromOption($options['toolChoice'], $options['tools'] ?? []);

            if (!empty($options['tools'])) {
                $payload['tool_choice'] = $choice->toolName !== null
                    ? ['type' => 'function', 'function' => ['name' => $choice->toolName]]
                    : match ($choice->mode) {
                        ToolChoice::NONE => 'none',
                        ToolChoice::REQUIRED => 'required',
                        default => 'auto',
                    };
            }
        }

        // Reasoning effort. DeepSeek nests it, and thinking is on by default, so "none" has to
        // disable it explicitly rather than simply omitting the field.
        $effort = $this->effortFor($options);

        if ($effort !== null) {
            $payload['thinking'] = $this->thinkingFor($effort, (string) ($options['model'] ?? $this->defaultModel));
        }

        return $payload;
    }

    /**
     * The effort this request asks for: the per-call option, else the provider default.
     *
     * @param array<string, mixed> $options The caller's request options
     *
     * @throws UnknownEffortException When the level is not one core defines
     */
    private function effortFor(array $options): ?Effort
    {
        if (!isset($options['effort'])) {
            return $this->defaultEffort;
        }

        $level = (string) $options['effort'];

        return Effort::tryFrom($level) ?? throw new UnknownEffortException($level);
    }

    /**
     * Build DeepSeek's nested thinking object.
     *
     * Its scale is low, high and max, with no medium. Pro currently treats low as high, so it is
     * not offered there rather than being sent and quietly upgraded.
     *
     * @return array{type: string, reasoning_effort?: string}
     */
    private function thinkingFor(Effort $effort, string $model): array
    {
        if (!$effort->thinks()) {
            return ['type' => 'disabled'];
        }

        // The model answers for itself when we know it; an unknown ID is read by name.
        $offered = DeepSeekModel::tryFrom($model)?->effortLevels()
            ?? (str_contains($model, 'pro')
                ? [Effort::High, Effort::Maximum]
                : [Effort::Low, Effort::High, Effort::Maximum]);

        $narrowed = $effort->nearestOf($offered);

        return [
            'type' => 'enabled',
            'reasoning_effort' => $narrowed === Effort::Maximum ? 'max' : $narrowed->value,
        ];
    }

    /**
     * Refuse temperature while thinking, which DeepSeek ignores with a deprecation warning.
     *
     * @throws ProviderException When thinking is on and a sampling parameter was given
     */
    private function assertSamplingAllowed(array $options): void
    {
        $effort = $this->effortFor($options);

        if ($effort === null || !$effort->thinks()) {
            return;
        }

        throw new ProviderException(
            'DeepSeek ignores "temperature" in thinking mode. Remove it, or ask for effort "none".',
            $this->getName(),
        );
    }

    /**
     * Keep the reasoning behind a turn's tool calls so the next request can send it back.
     *
     * @param array<string, mixed> $message The assistant message DeepSeek returned
     */
    private function rememberReasoning(array $message): void
    {
        $reasoning = $message['reasoning_content'] ?? null;

        if (!is_string($reasoning) || $reasoning === '') {
            return;
        }

        foreach ($message['tool_calls'] ?? [] as $call) {
            if (isset($call['id'])) {
                $this->reasoning[(string) $call['id']] = $reasoning;
            }
        }
    }

    /**
     * The reasoning that produced these tool calls, if this instance saw it.
     *
     * @param ToolCall[] $toolCalls
     */
    private function reasoningBehind(array $toolCalls): ?string
    {
        foreach ($toolCalls as $toolCall) {
            if (isset($this->reasoning[$toolCall->id])) {
                return $this->reasoning[$toolCall->id];
            }
        }

        return null;
    }

    /**
     * Convert a Message to OpenAI-compatible API format.
     */
    private function convertMessage(Message $message): array
    {
        $apiMessage = [
            'role' => $this->convertRole($message->role),
        ];

        if ($message->isTool()) {
            $apiMessage['role'] = 'tool';
            $apiMessage['content'] = $message->content;
            $apiMessage['tool_call_id'] = $message->toolCallId;
        } elseif ($message->hasToolCalls()) {
            $apiMessage['content'] = $message->getText() ?: null;

            $reasoning = $this->reasoningBehind($message->toolCalls);

            if ($reasoning !== null) {
                $apiMessage['reasoning_content'] = $reasoning;
            }

            $apiMessage['tool_calls'] = array_map(function (ToolCall $tc) {
                return [
                    'id' => $tc->id,
                    'type' => 'function',
                    'function' => [
                        'name' => $tc->name,
                        'arguments' => $tc->argumentsAsJson(),
                    ],
                ];
            }, $message->toolCalls);
        } elseif (is_array($message->content)) {
            $apiMessage['content'] = $this->convertMultimodalContent($message->content);
        } else {
            $apiMessage['content'] = $message->content;
        }

        return $apiMessage;
    }

    /**
     * Convert multimodal content to OpenAI-compatible format.
     */
    private function convertMultimodalContent(array $content): array
    {
        $parts = [];

        foreach ($content as $part) {
            if ($part['type'] === 'text') {
                $parts[] = ['type' => 'text', 'text' => $part['text']];
            } elseif ($part['type'] === 'image') {
                $source = $part['source'];
                if ($source['type'] === 'url') {
                    $parts[] = [
                        'type' => 'image_url',
                        'image_url' => ['url' => $source['url']],
                    ];
                } else {
                    $parts[] = [
                        'type' => 'image_url',
                        'image_url' => [
                            'url' => "data:{$source['media_type']};base64,{$source['data']}",
                        ],
                    ];
                }
            }
        }

        return $parts;
    }

    /**
     * Convert tools from PapiAI format to OpenAI-compatible format.
     */
    private function convertTools(array $tools): array
    {
        $openaiTools = [];

        foreach ($tools as $tool) {
            if (is_array($tool)) {
                $openaiTools[] = [
                    'type' => 'function',
                    'function' => [
                        'name' => $tool['name'],
                        'description' => $tool['description'],
                        'parameters' => (new WireSchema($tool['input_schema'] ?? $tool['parameters'] ?? ['type' => 'object']))->toArray(),
                    ],
                ];
            }
        }

        return $openaiTools;
    }

    /**
     * Convert Role to OpenAI-compatible role string.
     */
    private function convertRole(Role $role): string
    {
        return match ($role) {
            Role::System => 'system',
            Role::User => 'user',
            Role::Assistant => 'assistant',
            Role::Tool => 'tool',
        };
    }

    /**
     * The URL chat and streaming post to. Protected so a test double can point it elsewhere.
     */
    protected function chatUrl(): string
    {
        return self::API_URL;
    }

    /**
     * Send a synchronous POST request to the DeepSeek API.
     *
     * @param array $payload JSON-encodable request body
     *
     * @return array Decoded JSON response body
     *
     * @throws AuthenticationException When the API key is invalid (HTTP 401)
     * @throws RateLimitException      When rate limits are exceeded (HTTP 429)
     * @throws ProviderException       When the API returns any other error (HTTP 4xx/5xx)
     * @throws RuntimeException        When the cURL request itself fails
     */
    protected function request(array $payload): array
    {
        $ch = curl_init($this->chatUrl());

        curl_setopt_array($ch, [
            CURLOPT_POST => true,
            CURLOPT_POSTFIELDS => json_encode($payload),
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_HTTPHEADER => [
                'Content-Type: application/json',
                'Authorization: Bearer ' . $this->apiKey,
            ],
        ]);
        $this->timeouts->applyTo($ch);

        $response = curl_exec($ch);
        $this->timeouts->throwIfTimedOut($ch, $this->getName());
        $httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);
        $error = curl_error($ch);

        if ($error !== '') {
            throw new RuntimeException("DeepSeek API request failed: {$error}");
        }

        $data = json_decode($response, true);

        if ($httpCode >= 400) {
            $this->throwForStatusCode($httpCode, $data);
        }

        return $data;
    }

    /**
     * Throw the appropriate exception based on HTTP status code.
     *
     * Maps HTTP 401 to AuthenticationException, 429 to RateLimitException,
     * and all other error codes to ProviderException.
     *
     * @param int        $httpCode HTTP response status code
     * @param array|null $data     Decoded JSON response body, if available
     *
     * @throws AuthenticationException When HTTP 401 (invalid API key)
     * @throws RateLimitException      When HTTP 429 (rate limit exceeded)
     * @throws ProviderException       For all other HTTP error codes
     */
    protected function throwForStatusCode(int $httpCode, ?array $data): never
    {
        $errorMessage = $data['error']['message'] ?? 'Unknown error';

        if ($httpCode === 401) {
            throw new AuthenticationException(
                $this->getName(),
                $httpCode,
                $data,
            );
        }

        if ($httpCode === 429) {
            throw new RateLimitException(
                $this->getName(),
                statusCode: $httpCode,
                responseBody: $data,
            );
        }

        throw new ProviderException(
            "DeepSeek API error ({$httpCode}): {$errorMessage}",
            $this->getName(),
            $httpCode,
            $data,
        );
    }

    /**
     * Send a streaming POST request to the DeepSeek API.
     *
     * Buffers the full SSE response, then parses and yields each event as a decoded array.
     *
     * @param array $payload JSON-encodable request body (must include stream: true)
     *
     * @return Generator<array> Decoded JSON events from the SSE stream
     */
    protected function streamRequest(array $payload): Generator
    {
        $ch = curl_init($this->chatUrl());

        $buffer = '';
        curl_setopt_array($ch, [
            CURLOPT_POST => true,
            CURLOPT_POSTFIELDS => json_encode($payload),
            CURLOPT_HTTPHEADER => [
                'Content-Type: application/json',
                'Authorization: Bearer ' . $this->apiKey,
            ],
            CURLOPT_WRITEFUNCTION => function ($ch, $data) use (&$buffer) {
                $buffer .= $data;

                return strlen($data);
            },
        ]);
        $this->timeouts->applyToStream($ch);

        curl_exec($ch);
        $this->timeouts->throwIfTimedOut($ch, $this->getName());

        yield from $this->eventsIn((int) curl_getinfo($ch, CURLINFO_HTTP_CODE), curl_error($ch), $buffer);
    }

    /**
     * The events of a streamed response, or the failure that came in their place: a request
     * that never reached the API, or one it refused.
     *
     * @return Generator<int, array<array-key, mixed>>
     */
    protected function eventsIn(int $httpCode, string $transportError, string $body): Generator
    {
        if ($transportError !== '') {
            throw new RuntimeException("DeepSeek API request failed: {$transportError}");
        }

        if ($httpCode >= 400) {
            $refusal = json_decode($body, true);
            $this->throwForStatusCode($httpCode, is_array($refusal) ? $refusal : null);
        }

        foreach (explode("\n", $body) as $line) {
            $line = trim($line);

            if (!str_starts_with($line, 'data: ')) {
                continue;
            }

            $json = substr($line, 6);

            if ($json === '[DONE]') {
                break;
            }

            $event = json_decode($json, true);

            if (is_array($event)) {
                yield $event;
            }
        }
    }
}

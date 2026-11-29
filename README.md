# PapiAI DeepSeek Provider

[![CI](https://github.com/papi-ai/deepseek/workflows/CI/badge.svg)](https://github.com/papi-ai/deepseek/actions?query=workflow%3ACI) [![Latest Version](https://img.shields.io/packagist/v/papi-ai/deepseek.svg)](https://packagist.org/packages/papi-ai/deepseek) [![Total Downloads](https://img.shields.io/packagist/dt/papi-ai/deepseek.svg)](https://packagist.org/packages/papi-ai/deepseek) [![PHP Version](https://img.shields.io/packagist/php-v/papi-ai/deepseek.svg)](https://packagist.org/packages/papi-ai/deepseek) [![License](https://img.shields.io/packagist/l/papi-ai/deepseek.svg)](https://packagist.org/packages/papi-ai/deepseek)

DeepSeek provider for [PapiAI](https://github.com/papi-ai/papi-core) - A simple but powerful PHP library for building AI agents.

## Installation

```bash
composer require papi-ai/deepseek
```

## Usage

```php
use PapiAI\Core\Agent;
use PapiAI\DeepSeek\DeepSeekProvider;

$provider = new DeepSeekProvider(
    apiKey: $_ENV['DEEPSEEK_API_KEY'],
);

$agent = new Agent(
    provider: $provider,
    instructions: 'You are a helpful assistant.',
);

$response = $agent->run('Hello!');
echo $response->text;
```

## Available Models

```php
DeepSeekProvider::MODEL_DEEPSEEK_FLASH   // 'deepseek-flash' (default)
DeepSeekProvider::MODEL_DEEPSEEK_V4_PRO  // 'deepseek-v4-pro'
```

`deepseek-flash` is the name DeepSeek documents for the current Flash generation and it follows the generation forward; the versioned `MODEL_DEEPSEEK_V4_FLASH` was retired on 10 September 2026 and is only routed "temporarily". `MODEL_DEEPSEEK_CHAT` and `MODEL_DEEPSEEK_REASONER` were discontinued on 24 July 2026 and requests using them fail. All three constants are still shipped, deprecated. The V4 family replaces the old chat and reasoner split, with the neutral `effort` option controlling how hard the model thinks.


## Features

- Tool/function calling
- Structured output: JSON mode is switched on, and the agent states the schema in the prompt, since DeepSeek takes none
- Streaming support

## Timeouts

A call is given up on after 10 seconds without a connection, or 600 seconds in all. A stream has
no total: it is given up on after 300 seconds of silence instead, so a long answer is never cut for
being long. Either way the provider throws `PapiAI\Core\Exception\TimeoutException`, a
`ProviderException`.

```php
use PapiAI\Core\Http\Timeouts;
use PapiAI\DeepSeek\DeepSeekProvider;

$provider = new DeepSeekProvider(
    apiKey: $apiKey,
    timeouts: new Timeouts(connect: 5, total: 120, idle: 60),
);
```

By name, the settings are `connect_timeout`, `timeout` and `stream_idle_timeout`, in seconds.

The requests themselves go through core's `TransportInterface`. Pass `transport:` to the constructor
to stand in for the network in a test; see
[The Transport](https://github.com/papi-ai/papi-core#the-transport) in papi-core.

## Creating It by Name

An application that picks its provider from configuration can build this one without naming
its class:

```php
use PapiAI\Core\Factory\ComposerDiscovery;
use PapiAI\Core\Factory\ProviderRegistry;

$registry = new ProviderRegistry(new ComposerDiscovery());

$provider = $registry->create('deepseek', [
    'api_key' => $_ENV['DEEPSEEK_API_KEY'],
]);
```

It takes `api_key` (required), `model`, `max_tokens` and `effort`. Anything it is not given falls
back to the constructor's defaults, and a missing or unknown setting throws `ConfigurationException`
before any request is made.

## License

MIT

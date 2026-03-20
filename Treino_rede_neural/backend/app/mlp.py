from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from .schemas import LayerSpec, OutputSpec


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def activation_forward(name: str, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return sigmoid(z)
    return z


def activation_backward(name: str, activated: np.ndarray, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "tanh":
        return 1.0 - np.square(activated)
    if name == "sigmoid":
        return activated * (1.0 - activated)
    return np.ones_like(z)


@dataclass
class DenseLayer:
    weights: np.ndarray
    bias: np.ndarray
    activation: str


@dataclass
class OutputHead:
    name: str
    task: str
    output_dim: int
    weights: np.ndarray
    bias: np.ndarray
    classes: list[str] | None


@dataclass
class ForwardCache:
    inputs: list[np.ndarray]
    z_values: list[np.ndarray]
    activations: list[np.ndarray]
    shared_output: np.ndarray


class DidacticMLP:
    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[LayerSpec],
        outputs: list[OutputSpec],
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_layers: list[DenseLayer] = []
        self.output_heads: list[OutputHead] = []
        self.rng = np.random.default_rng(seed)

        previous_dim = input_dim
        for spec in hidden_layers:
            scale = np.sqrt(2.0 / max(previous_dim, 1))
            weights = self.rng.normal(0.0, scale, size=(previous_dim, spec.units))
            bias = np.zeros((1, spec.units), dtype=np.float64)
            self.hidden_layers.append(
                DenseLayer(weights=weights.astype(np.float64), bias=bias, activation=spec.activation)
            )
            previous_dim = spec.units

        shared_dim = previous_dim
        for output in outputs:
            scale = np.sqrt(1.0 / max(shared_dim, 1))
            weights = self.rng.normal(0.0, scale, size=(shared_dim, output.output_dim))
            bias = np.zeros((1, output.output_dim), dtype=np.float64)
            self.output_heads.append(
                OutputHead(
                    name=output.name,
                    task=output.task,
                    output_dim=output.output_dim,
                    weights=weights.astype(np.float64),
                    bias=bias,
                    classes=output.classes,
                )
            )

    def clone(self) -> "DidacticMLP":
        return copy.deepcopy(self)

    def forward(self, x: np.ndarray) -> tuple[dict[str, np.ndarray], ForwardCache]:
        inputs: list[np.ndarray] = []
        z_values: list[np.ndarray] = []
        activations: list[np.ndarray] = []
        current = x

        for layer in self.hidden_layers:
            inputs.append(current)
            z_value = current @ layer.weights + layer.bias
            current = activation_forward(layer.activation, z_value)
            z_values.append(z_value)
            activations.append(current)

        shared_output = current
        predictions: dict[str, np.ndarray] = {}
        for head in self.output_heads:
            predictions[head.name] = shared_output @ head.weights + head.bias

        return predictions, ForwardCache(
            inputs=inputs,
            z_values=z_values,
            activations=activations,
            shared_output=shared_output,
        )

    def compute_loss_and_gradients(
        self,
        predictions: dict[str, np.ndarray],
        targets: dict[str, np.ndarray],
        losses: dict[str, str],
    ) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
        total_loss = 0.0
        loss_by_output: dict[str, float] = {}
        gradients: dict[str, np.ndarray] = {}

        for head in self.output_heads:
            logits = predictions[head.name]
            target = targets[head.name]
            loss_name = losses[head.name]

            if head.task == "regression":
                diff = logits - target
                if loss_name == "mae":
                    loss = float(np.mean(np.abs(diff)))
                    grad = np.sign(diff) / diff.size
                else:
                    loss = float(np.mean(np.square(diff)))
                    grad = 2.0 * diff / diff.size
            else:
                if head.output_dim == 1:
                    probabilities = sigmoid(logits)
                    eps = 1e-8
                    loss = float(
                        -np.mean(
                            target * np.log(probabilities + eps)
                            + (1.0 - target) * np.log(1.0 - probabilities + eps)
                        )
                    )
                    grad = (probabilities - target) / target.shape[0]
                else:
                    probabilities = softmax(logits)
                    indices = target.astype(int).reshape(-1)
                    eps = 1e-8
                    loss = float(-np.mean(np.log(probabilities[np.arange(len(indices)), indices] + eps)))
                    grad = probabilities
                    grad[np.arange(len(indices)), indices] -= 1.0
                    grad /= len(indices)

            total_loss += loss
            loss_by_output[head.name] = loss
            gradients[head.name] = grad

        return total_loss, loss_by_output, gradients

    def backward(
        self,
        cache: ForwardCache,
        output_gradients: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        grads: dict[str, np.ndarray] = {}
        shared_gradient = np.zeros_like(cache.shared_output)

        for head in self.output_heads:
            grad_output = output_gradients[head.name]
            grads[f"head::{head.name}::weights"] = cache.shared_output.T @ grad_output
            grads[f"head::{head.name}::bias"] = np.sum(grad_output, axis=0, keepdims=True)
            shared_gradient += grad_output @ head.weights.T

        for index in reversed(range(len(self.hidden_layers))):
            layer = self.hidden_layers[index]
            activated = cache.activations[index]
            z_value = cache.z_values[index]
            layer_input = cache.inputs[index]
            delta = shared_gradient * activation_backward(layer.activation, activated, z_value)
            grads[f"hidden::{index}::weights"] = layer_input.T @ delta
            grads[f"hidden::{index}::bias"] = np.sum(delta, axis=0, keepdims=True)
            shared_gradient = delta @ layer.weights.T

        return grads

    def parameter_arrays(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for index, layer in enumerate(self.hidden_layers):
            arrays[f"hidden::{index}::weights"] = layer.weights
            arrays[f"hidden::{index}::bias"] = layer.bias
        for head in self.output_heads:
            arrays[f"head::{head.name}::weights"] = head.weights
            arrays[f"head::{head.name}::bias"] = head.bias
        return arrays

    def apply_gradients(
        self,
        gradients: dict[str, np.ndarray],
        optimizer_state: dict[str, dict[str, np.ndarray]],
        optimizer_name: str,
        learning_rate: float,
        beta: float,
        beta1: float,
        beta2: float,
        epsilon: float,
        step: int,
    ) -> None:
        for key, parameter in self.parameter_arrays().items():
            grad = gradients[key]
            state = optimizer_state.setdefault(key, {})

            if optimizer_name == "momentum":
                velocity = state.setdefault("velocity", np.zeros_like(parameter))
                velocity[:] = beta * velocity - learning_rate * grad
                parameter += velocity
                continue

            if optimizer_name == "adam":
                first = state.setdefault("first", np.zeros_like(parameter))
                second = state.setdefault("second", np.zeros_like(parameter))
                first[:] = beta1 * first + (1.0 - beta1) * grad
                second[:] = beta2 * second + (1.0 - beta2) * np.square(grad)
                first_hat = first / (1.0 - beta1**step)
                second_hat = second / (1.0 - beta2**step)
                parameter -= learning_rate * first_hat / (np.sqrt(second_hat) + epsilon)
                continue

            parameter -= learning_rate * grad

    def reset_weights(self, seed: int | None = None) -> None:
        """Reinitializes all weights and biases with the same He/Xavier scheme used in __init__."""
        rng = np.random.default_rng(seed)
        previous_dim = self.input_dim
        for layer in self.hidden_layers:
            units = layer.weights.shape[1]
            scale = np.sqrt(2.0 / max(previous_dim, 1))
            layer.weights[:] = rng.normal(0.0, scale, size=(previous_dim, units))
            layer.bias[:] = 0.0
            previous_dim = units
        shared_dim = previous_dim
        for head in self.output_heads:
            scale = np.sqrt(1.0 / max(shared_dim, 1))
            head.weights[:] = rng.normal(0.0, scale, size=(shared_dim, head.output_dim))
            head.bias[:] = 0.0

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        predictions, _ = self.forward(x)
        return predictions

    def metrics(self, predictions: dict[str, np.ndarray], targets: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        metrics: dict[str, dict[str, float]] = {}
        for head in self.output_heads:
            pred = predictions[head.name]
            target = targets[head.name]
            if head.task == "regression":
                metrics[head.name] = {"mae": float(np.mean(np.abs(pred - target)))}
                continue

            if head.output_dim == 1:
                predicted_classes = (sigmoid(pred) >= 0.5).astype(int).reshape(-1)
                expected = target.astype(int).reshape(-1)
            else:
                predicted_classes = np.argmax(softmax(pred), axis=1)
                expected = target.astype(int).reshape(-1)

            metrics[head.name] = {"accuracy": float(np.mean(predicted_classes == expected))}

        return metrics

    def export_arrays(self) -> dict[str, np.ndarray]:
        return {key.replace("::", "__"): value for key, value in self.parameter_arrays().items()}

    def load_arrays(self, arrays: dict[str, Any]) -> None:
        parameters = self.parameter_arrays()
        for key, parameter in parameters.items():
            exported_key = key.replace("::", "__")
            if exported_key not in arrays:
                raise ValueError(f"Parâmetro ausente no arquivo importado: {exported_key}")
            parameter[:] = np.array(arrays[exported_key], dtype=np.float64)

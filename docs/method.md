# Method

## The model

A convolutional CTC reader. Six 3x3 convolutions with batch norm pool a 64 x 192 image down to a
sequence of 48 steps, a linear layer projects each step, four dilated 1-D convolution blocks mix
neighbouring steps, and a CTC head names a character or a blank at each step. With 36 characters it
has 815,813 parameters, about 3.3 MB as fp32 ONNX.

It has **no recurrent layers**. The GRU version we tried never left the loss plateau on Apple's
MPS backend; the dilated convolutions train there and export to ONNX cleanly.

CTC needs no character positions, only the label, and handles varying lengths.

## Training notes

- AdamW with a one-cycle schedule and gradient clipping.
- On MPS: keep tensors contiguous after `permute`, use reflection padding in `grid_sample`, and
  compute the CTC loss on the CPU.
- The loss sits high for part of the first epoch and then falls quickly. Wait before judging a run.
- CUDA is untested.

## What transfers

- **Start with synthetic data.** It is unlimited, exactly labelled, and shows whether the model and
  pipeline work before you collect anything.
- **Check your labels by hand.** Weak labels from another reader, whether a person in a hurry or a
  large model, can be systematically wrong, and a model will learn the same mistakes.
- **A model can beat the reader that labelled it.** Which is why it has to be measured against
  hand labels and not against agreement with that reader.
- **Confidence may not separate right from wrong.** Read the coverage table in the report before
  you rely on a threshold.

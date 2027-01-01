# Responsible use

> For learning and research, and for systems you own or have written permission to test. Do not use it
> against sites whose terms forbid automated access or captcha solving, and do not use it to get around
> rate limits or access controls. You are responsible for complying with the law and with those terms.
> The project ships no site-specific models, data or integrations, and does not accept contributions
> that add them.

## The model in the browser demo

The [browser demo](../demo/README.md) does ship a trained model, under Apache-2.0, and anyone who
opens the page can download it. It learned only from this repository's generator. It cannot read what
that generator did not draw: other sites' captchas, photographs, handwriting, lower case, punctuation
or any length but five characters. In a font it never trained on it reads about 87 in 100 exactly.

## Before you point it at anything

- Do you own the system, or hold written permission to test it?
- Do its terms allow automated access? A captcha is usually a sign that they do not.
- Is there an API, an export or a bulk download that gives you the same thing with consent?

## If you run a captcha

A model this small, trained on generated images, can be built on a laptop in minutes. Treat an
image captcha of this kind as a speed bump, not as access control. Rate limits, proof of
possession and server-side abuse detection do not depend on a machine failing to read text.

## Your data

Images you collect may carry personal information or be covered by someone's terms. Do not publish
a dataset, or weights trained on it, without the right to do so.

This note states the project's intent. It cannot prevent misuse.

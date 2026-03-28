"""Generate deterministic test documents for effectiveness testing."""

from __future__ import annotations


def generate_test_document() -> str:
    """Return a hardcoded markdown document about the Eiffel Tower.

    The document contains at least 200 words, uses ``#`` headers, and
    includes multiple paragraphs of factual content suitable for LLM
    summarisation tasks.

    Returns
    -------
    str
        Markdown-formatted text.
    """
    return """\
# The Eiffel Tower

## History and Construction

The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars \
in Paris, France. It was designed by the engineer Gustave Eiffel and his \
company for the 1889 World's Fair, held to celebrate the centennial of the \
French Revolution. Construction began in January 1887 and was completed in \
March 1889, taking just over two years. At the time of its completion the \
tower stood approximately 300 metres tall, making it the tallest man-made \
structure in the world until the Chrysler Building surpassed it in 1930.

## Design and Engineering

The tower is composed of over 18,000 individual iron pieces joined by more \
than 2.5 million rivets. Its open lattice design was chosen to reduce wind \
resistance, a critical consideration given the structure's height. The base \
consists of four massive arched legs that converge as they rise, meeting at \
the top in a single slender column. Three observation platforms are accessible \
to visitors, with the highest platform situated at 276 metres above ground \
level. The total weight of the iron structure is roughly 7,300 tonnes.

## Cultural Significance

Initially criticised by many prominent French artists and intellectuals who \
considered it an eyesore, the Eiffel Tower has since become one of the most \
recognisable landmarks in the world and a global icon of France. It attracts \
nearly seven million visitors each year, making it the most visited paid \
monument on the planet. The tower has served numerous practical purposes over \
the decades, including use as a radio transmission antenna, a weather \
observation station, and a scientific laboratory. During the First World War \
it was used to intercept enemy radio communications.

## Modern Day

Today the Eiffel Tower remains a centrepiece of the Parisian skyline. It is \
illuminated each evening by thousands of lights and features a sparkling \
display on the hour after dark. The surrounding Champ de Mars gardens provide \
a popular gathering place for both tourists and locals. Ongoing maintenance \
ensures the structure remains safe and visually striking, with a complete \
repainting cycle occurring approximately every seven years using around sixty \
tonnes of paint.\
"""

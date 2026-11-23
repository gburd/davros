/*
 * quant/fit_calib.c: the fit mode's built-in calibration text (quant/fit.h,
 * fit_calib_text).  When no --fit-imatrix is given, the importance matrix is
 * measured on this: a few hundred words each of plain prose, dialogue, a
 * recipe, numbers and code, so every kind of input a chat model sees moves
 * its activations.  Written for davros; it is not taken from any corpus.
 */
#include "quant/fit_calib.h"

#include <string.h>

/* Pieces under C99's 4095-byte literal limit, joined once. */
static const char *const k_parts[] = {

    "The river town woke slowly that spring. Fishing boats left before the light, and by the time "
    "the bakery opened its shutters the harbor smelled of salt, diesel and warm bread. Mara walked "
    "the long way to the library, past the closed cinema and the square where the market would "
    "stand on Saturday. She had borrowed a book about the history of bridges and meant to return "
    "it before anyone noticed how late it was. The librarian, a patient man with ink on his "
    "fingers, only smiled and asked whether the chapter on suspension cables had been as good as "
    "she hoped. It had been better, she said, because it explained why the old stone bridge "
    "upstream had stood for four hundred years while the iron one built beside it rusted away in "
    "sixty.\n\n"
    "\"Do you think we will ever replace it?\" she asked.\n"
    "\"Not while the council argues about the budget,\" he said. \"They have argued since 1987. "
    "Every year someone draws a new plan, and every year the plan goes into a drawer.\"\n"
    "\"Then I will draw one too,\" Mara said, \"and I will make sure it does not fit in a "
    "drawer.\"\n\n"
    "Question: What is the capital of France, and which river runs through it?\n"
    "Answer: The capital of France is Paris. The Seine runs through the city, from the southeast "
    "to the west, and divides it into the Right Bank and the Left Bank.\n\n"
    "Question: A train leaves at 9:40 and arrives at 13:05. How long is the journey?\n"
    "Answer: From 9:40 to 12:40 is three hours, and from 12:40 to 13:05 is twenty-five minutes, "
    "so the journey takes 3 hours and 25 minutes.\n\n",
    "Lentil soup for four. Ingredients: 250 g red lentils, 1 onion, 2 carrots, 2 cloves of "
    "garlic, 1 teaspoon of ground cumin, 1 litre of vegetable stock, the juice of half a lemon, "
    "salt and pepper. Chop the onion and the carrots and soften them in olive oil for eight "
    "minutes. Add the garlic and the cumin and stir for one minute. Rinse the lentils, add them "
    "with the stock, and simmer for twenty minutes until they fall apart. Blend half of the soup, "
    "stir it back in, season, and finish with the lemon juice.\n\n"
    "Quarterly figures: revenue rose 12.4% to $3.81 million, operating costs fell from $2.95 "
    "million to $2.71 million, and the margin improved by 6.2 percentage points. Headcount grew "
    "from 41 to 47. The board approved a dividend of 0.35 per share, payable on 15 July 2026.\n\n"
    "def binary_search(items, target):\n"
    "    \"\"\"Return the index of target in the sorted list items, or -1.\"\"\"\n"
    "    lo, hi = 0, len(items) - 1\n"
    "    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n"
    "        if items[mid] == target:\n"
    "            return mid\n"
    "        if items[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n\n"
    "#include <stdio.h>\n"
    "int main(void) {\n"
    "    for (int i = 1; i <= 15; i++)\n"
    "        printf(\"%d\\n\", i % 15 == 0 ? -15 : i % 5 == 0 ? -5 : i % 3 == 0 ? -3 : i);\n"
    "    return 0;\n"
    "}\n\n"
    "SELECT customer_id, COUNT(*) AS orders, SUM(total) AS spent FROM orders WHERE created_at >= "
    "'2026-01-01' GROUP BY customer_id HAVING COUNT(*) > 3 ORDER BY spent DESC LIMIT 10;\n\n",
    "Photosynthesis turns light, water and carbon dioxide into sugar and oxygen. In the "
    "chloroplasts, chlorophyll absorbs red and blue light and reflects green, which is why "
    "leaves look green. The light reactions split water and store energy in ATP and NADPH; the "
    "Calvin cycle then uses that energy to fix carbon from the air into three-carbon sugars, "
    "which the plant builds into glucose, starch and cellulose.\n\n"
    "Dear Mr. Okafor, thank you for your letter of 3 March. I am sorry the parcel arrived "
    "damaged. We have sent a replacement by express delivery, and you should receive it within "
    "two working days. Please keep the damaged item; there is no need to return it. If anything "
    "else goes wrong, write to me directly and I will see to it myself. Kind regards, Ingrid "
    "Halvorsen, Customer Service.\n\n"
    "In 1858 the summer was so hot that the Thames, full of the city's sewage, gave off a smell "
    "Londoners called the Great Stink. Parliament, sitting beside the river, could no longer "
    "ignore it. Within weeks it funded Joseph Bazalgette's plan for intercepting sewers along "
    "both banks, carrying the waste east, past the city, before it reached the river. The "
    "embankments he built still carry traffic, trains and pipes today, and cholera, which had "
    "killed tens of thousands, never returned to London on that scale.\n\n"
    "Les enfants jouaient dans le jardin pendant que leurs parents preparaient le diner. "
    "Der Zug nach Berlin hat heute zwanzig Minuten Verspaetung. El mercado abre a las ocho de "
    "la manana y cierra a las dos de la tarde.\n\n",
    "Step 1: measure twice. Step 2: cut once. Step 3: sand the edges, check that the joint is "
    "square, and glue it with the clamps tight but not so tight that the glue squeezes out "
    "completely. Let it cure overnight before you put any load on it.\n",
};

const char *fit_calib_text(void) {
    static char text[8192];
    if (!text[0]) {
        size_t o = 0;
        for (size_t i = 0; i < sizeof(k_parts) / sizeof(k_parts[0]); i++) {
            size_t n = strlen(k_parts[i]);
            if (o + n >= sizeof(text)) break;
            memcpy(text + o, k_parts[i], n);
            o += n;
        }
        text[o] = '\0';
    }
    return text;
}

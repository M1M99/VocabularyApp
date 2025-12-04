from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from vocabulary.utils.word2helpers import train_single_pair, translate_sentence


@csrf_exempt
def translate_api(request):
    translation = None
    input_sentence = ""

    if request.method == "POST":
        input_sentence = request.POST.get("sentence", "").strip()
        correct = request.POST.get("correct", "").strip()

        if input_sentence and correct:
            train_single_pair(input_sentence, correct)
        else:
            if input_sentence:
                translation = translate_sentence(input_sentence)

    return render(request, "vocabulary/main.html", {
        "input": input_sentence,
        "translation": translation
    })
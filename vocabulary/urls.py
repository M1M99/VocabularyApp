from django.urls import path
from . import views

urlpatterns = [
    # path("", views.get_movies, name="get_movies"),
    path("", views.translate_api, name="translate_api"),

]

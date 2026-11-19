from kaggle.api.kaggle_api_extended import KaggleApi


def submit_to_kaggle(competition, file_path, message):
    api = KaggleApi()
    api.authenticate()  # reads KAGGLE_API_TOKEN from env
    api.competition_submit(file_name=file_path, message=message, competition=competition)


if __name__ == "__main__":
    competition = "comp-472-project-fall-2026-concordia"
    # file_path = "data/sample_submission.csv"
    file_path = "out/submission.csv"
    message = "submission message"

    submit_to_kaggle(competition, file_path, message)

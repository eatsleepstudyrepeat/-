from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("storage", "0003_batch_analysis_snapshot")]

    operations = [
        migrations.AddField(
            model_name="site",
            name="is_archived",
            field=models.BooleanField(default=False, verbose_name="Архивный объект"),
        ),
    ]
